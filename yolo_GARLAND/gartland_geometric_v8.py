# %% [markdown]
# # Gartland Geometric v8 — Multi-Otsu + RANSAC + LoG + Canny + Radon + Canonical Rotation
#
# **Pipeline khác hoàn toàn v7:**
# - Multi-Otsu + Adaptive threshold bone segmentation (Liao 2001)
# - RANSAC line fitting cho shaft (Fischler & Bolles 1981) — chịu được 50% outlier
# - LoG blob detection cho capitellum (Marr & Hildreth 1980; Lindeberg 1994)
# - Auto-Canny + Sobel posterior continuity
# - Radon transform AP vs Lateral view classification
# - Canonical coordinate system (rotate shaft to vertical)
# - YOLO bbox hint cho fracture row
# - Clean 3-rule grading (Skaggs & Flynn 2010 thresholds)

# %% [markdown]
# ## 0. Imports & Config

# %%
import csv
import warnings
from pathlib import Path
from dataclasses import dataclass, asdict
from collections import Counter

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import pandas as pd
from scipy.ndimage import uniform_filter1d, binary_fill_holes
from tqdm.notebook import tqdm
from ultralytics import YOLO

# v8 additional dependencies
from sklearn.linear_model import RANSACRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler as _SS
from sklearn.exceptions import UndefinedMetricWarning
from skimage.filters import threshold_multiotsu
from skimage.feature import blob_log
from skimage.transform import radon
from skimage.morphology import remove_small_objects

# FIX #14: Suppress harmless R² warning từ RANSACRegressor
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

# ── Paths ─────────────────────────────────────────────────────────────────
BEST_PT   = Path('/kaggle/input/datasets/triubiquc/best-pt/best_yolo_garlan_v5.pt')
DATA_ROOT = Path('/kaggle/input/datasets/triubiquc/pediashf/st4')

OUT_DIR = Path('geometric_outputs_v8')
OUT_DIR.mkdir(exist_ok=True)

GARTLAND_LABELS = {
    1: 'Gartland I  (không/ít lệch)',
    2: 'Gartland II (lệch một phần)',
    3: 'Gartland III (lệch hoàn toàn)',
}
GRADE_COLORS = {1: '#2ecc71', 2: '#f39c12', 3: '#e74c3c'}

assert BEST_PT.exists(), f'Không tìm thấy model: {BEST_PT}'
print('Config v8 OK')
print(f'  Model  : {BEST_PT}')
print(f'  Data   : {DATA_ROOT}')
print(f'  Output : {OUT_DIR}')

# %% [markdown]
# ## 1. GeometricGartlandAnalyzer v8
#
# 5 optimizations vs v7:
# 1. Multi-Otsu + Adaptive threshold (vs single Otsu) — captures cortex + cancellous
# 2. RANSAC line fitting (vs polyfit) — robust to outliers
# 3. LoG blob detection (vs HoughCircles only) — scale-invariant
# 4. Auto-Canny + Sobel posterior continuity — adaptive thresholds
# 5. Radon view classifier — distinguishes AP from Lateral

# %%
@dataclass
class GeometricMetrics:
    displacement:           float
    angulation_deg:         float
    ahl_ratio:              float
    posterior_continuity:   float
    capitellum_confidence:  float
    is_lateral:             bool


class GeometricGartlandAnalyzer:
    """v8 with all 32 fixes applied:
    - Canonical coordinate system (Fix #19)
    - YOLO frac_row hint (Fix #31)
    - Joint-based fracture_row (Fix #17 v2, #24)
    - Conservative bone segmentation (Fix #20, #25, #27)
    - Shaft edges restricted to shaft zone (Fix #21)
    - Capitellum: joint zone upper, max_sigma=20, contrast scoring (Fix #15 v2, #4, #14)
    - Posterior: auto-Canny + Sobel P40 in bone (Fix #6)
    - max(pc_r, pc_l) instead of min (Fix #5)
    - Angulation: d2 top 25% of dist (Fix #32)
    - View classifier: Radon vertical detection (Fix #3, #28)
    """

    def __init__(self, roi_size: int = 512):
        self.S     = roi_size
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    # ═══ Public API ═══════════════════════════════════════════════════════

    def analyze(self, roi_bgr: np.ndarray,
                yolo_frac_row: int = None) -> GeometricMetrics:
        """
        FIX #31: Accept yolo_frac_row hint from YOLO bbox center.
        When provided, use it directly + skip canonical rotation.
        """
        roi  = cv2.resize(roi_bgr, (self.S, self.S))
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        enh  = self.clahe.apply(gray)
        bone = self._segment_bone(enh)

        # FIX #31: Canonical rotation only when NO YOLO hint
        if yolo_frac_row is None:
            rotation_deg = self._estimate_shaft_rotation(bone)
            if abs(rotation_deg) >= 5.0:
                center = (self.S // 2, self.S // 2)
                M      = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
                roi    = cv2.warpAffine(roi, M, (self.S, self.S),
                                        flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
                gray   = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                enh    = self.clahe.apply(gray)
                bone   = self._segment_bone(enh)

        lateral = self._is_lateral_view(bone)

        if yolo_frac_row is not None:
            frac_row = int(np.clip(yolo_frac_row, self.S * 0.15, self.S * 0.75))
        else:
            frac_row = self._fracture_row(bone)
        prox = bone[:frac_row, :]
        dist = bone[frac_row:, :]

        if not lateral:
            # FIX #16: AP view với bone asymmetry as secondary signal
            ap_disp = self._displacement(prox, dist)
            try:
                clean   = self._largest_component(bone)
                h_, w_  = clean.shape
                band_lo = max(0, frac_row - h_ // 12)
                band_hi = min(h_, frac_row + h_ // 12)
                lw_list, rw_list = [], []
                for r in range(band_lo, band_hi):
                    cols = np.where(clean[r] > 0)[0]
                    if len(cols) > 3:
                        mid = (cols.min() + cols.max()) / 2.0
                        lw_list.append(int((cols < mid).sum()))
                        rw_list.append(int((cols >= mid).sum()))
                if lw_list and rw_list:
                    lw, rw = float(np.mean(lw_list)), float(np.mean(rw_list))
                    asym = abs(lw - rw) / max(lw + rw, 1.0)
                else:
                    asym = 0.0
            except Exception:
                asym = 0.0
            return GeometricMetrics(
                displacement          = ap_disp + asym * 0.5,
                angulation_deg        = 0.0,
                ahl_ratio             = 0.0,
                posterior_continuity  = 0.5,
                capitellum_confidence = float(asym),
                is_lateral            = False,
            )

        ahl_ratio, cap_conf = self._ahl_ratio(enh, prox, frac_row)
        pc_r = self._posterior_continuity(bone, enh, frac_row, posterior_is_right=True)
        pc_l = self._posterior_continuity(bone, enh, frac_row, posterior_is_right=False)

        return GeometricMetrics(
            displacement          = self._displacement(prox, dist),
            angulation_deg        = self._angulation(prox, dist),
            ahl_ratio             = ahl_ratio,
            posterior_continuity  = max(pc_r, pc_l),    # FIX #5: max not min
            capitellum_confidence = cap_conf,
            is_lateral            = True,
        )

    def debug_image(self, roi_bgr: np.ndarray,
                    yolo_frac_row: int = None) -> np.ndarray:
        roi  = cv2.resize(roi_bgr, (self.S, self.S))
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        enh  = self.clahe.apply(gray)
        bone = self._segment_bone(enh)

        if yolo_frac_row is None:
            rotation_deg = self._estimate_shaft_rotation(bone)
            if abs(rotation_deg) >= 5.0:
                center = (self.S // 2, self.S // 2)
                M      = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
                roi    = cv2.warpAffine(roi, M, (self.S, self.S),
                                        flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
                gray   = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                enh    = self.clahe.apply(gray)
                bone   = self._segment_bone(enh)

        vis     = cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)
        lateral = self._is_lateral_view(bone)

        if yolo_frac_row is not None:
            frac_row = int(np.clip(yolo_frac_row, self.S * 0.15, self.S * 0.75))
        else:
            frac_row = self._fracture_row(bone)
        cv2.line(vis, (0, frac_row), (self.S, frac_row), (0, 255, 255), 2)

        if not lateral:
            cv2.putText(vis, 'AP VIEW — AHL N/A', (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 100, 255), 2)
            return vis

        prox                    = bone[:frac_row, :]
        lc, rc, lr2, rr2        = self._shaft_edges(prox)
        cap_result              = self._detect_capitellum_with_confidence(enh[frac_row:, :])
        chosen_coef, chosen_r2  = self._pick_anterior_edge(lc, rc, lr2, rr2, cap_result, frac_row)

        # Draw both shaft edges
        for coef, r2 in [(lc, lr2), (rc, rr2)]:
            if coef is None or r2 < 0.5:
                continue
            is_chosen = chosen_coef is not None and np.array_equal(coef, chosen_coef)
            x0 = int(np.clip(np.polyval(coef, 0),      0, self.S))
            x1 = int(np.clip(np.polyval(coef, self.S), 0, self.S))
            cv2.line(vis, (x0, 0), (x1, self.S),
                     (255, 80, 0) if is_chosen else (120, 80, 40),
                     2             if is_chosen else 1)

        if chosen_coef is not None:
            x0 = int(np.clip(np.polyval(chosen_coef, 0), 0, self.S))
            cv2.putText(vis, f'AHL R2={chosen_r2:.2f}', (max(x0 + 4, 4), 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 0), 1)

        if cap_result is not None:
            cx, cy, cr, _ = cap_result
            cv2.circle(vis, (cx, cy + frac_row), cr, (0, 165, 255), 2)
            cv2.drawMarker(vis, (cx, cy + frac_row), (0, 165, 255), cv2.MARKER_CROSS, 12, 2)

        return vis

    # ═══ OPT 1: Multi-Otsu + Adaptive Bone Segmentation ═══════════════════

    def _segment_bone(self, img: np.ndarray) -> np.ndarray:
        """Fix #27: Multi-Otsu + Adaptive(blockSize=71, C=-7) OR with conservative cleanup."""
        # Multi-Otsu (4 classes: air / soft tissue / cancellous / cortical)
        try:
            thresholds  = threshold_multiotsu(img, classes=4)
            bone_global = (img >= thresholds[1]).astype(np.uint8) * 255
        except Exception:
            _, bone_global = cv2.threshold(img, 0, 255,
                                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # FIX #27: Adaptive milder (blockSize=71, C=-7) balanced
        bone_local = cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            blockSize=71, C=-7,
        )

        combined = cv2.bitwise_or(bone_global, bone_local)

        # Open small to remove noise
        k_small  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k_small)

        # Close moderate (5×5) to connect nearby cortex
        k_med    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_med)

        # Remove small components + fill medullary holes
        mask_bool = combined.astype(bool)
        cleaned   = remove_small_objects(mask_bool, min_size=800)
        cleaned   = binary_fill_holes(cleaned)

        # Final open to break thin soft-tissue bridges
        final  = cleaned.astype(np.uint8) * 255
        k_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        final  = cv2.morphologyEx(final, cv2.MORPH_OPEN, k_thin)
        return final

    # ═══ FIX #19: Canonical rotation helper ════════════════════════════════

    def _estimate_shaft_rotation(self, bone: np.ndarray) -> float:
        """Estimate shaft tilt from top 35% of bone. Return angle ±20°."""
        clean   = self._largest_component(bone)
        h, w    = clean.shape
        top_end = int(h * 0.35)
        if top_end < 30:
            return 0.0

        pts = []
        for r in range(top_end):
            cols = np.where(clean[r] > 0)[0]
            if len(cols) > 5:
                pts.append([r, float(cols.mean())])

        if len(pts) < 15:
            return 0.0

        coef, r2 = self._fit_ransac(pts)
        if coef is None or r2 < 0.50:   # Fix #23: high R² required
            return 0.0

        slope     = float(coef[0])
        angle_rad = np.arctan(slope)
        angle_deg = float(np.degrees(angle_rad))
        return float(np.clip(angle_deg, -20.0, 20.0))

    # ═══ OPT 2: RANSAC Line Fitting ════════════════════════════════════════

    def _fit_ransac(self, pts: list, residual_threshold: float = 3.0):
        """RANSAC (Fischler & Bolles 1981): chịu được ~50% outlier."""
        if len(pts) < 10:
            return None, 0.0
        arr  = np.array(pts, dtype=float)
        rows = arr[:, 0].reshape(-1, 1)
        cols = arr[:, 1]
        try:
            n_min  = max(0.5, 10.0 / len(pts))
            ransac = RANSACRegressor(
                min_samples=n_min,
                residual_threshold=residual_threshold,
                max_trials=100, random_state=42,
            )
            ransac.fit(rows, cols)
            inlier_mask  = ransac.inlier_mask_
            inlier_ratio = float(inlier_mask.sum()) / len(inlier_mask)
            coef = np.array([float(ransac.estimator_.coef_[0]),
                             float(ransac.estimator_.intercept_)])
            pred   = np.polyval(coef, arr[inlier_mask, 0])
            c_in   = cols[inlier_mask]
            ss_res = float(np.sum((c_in - pred) ** 2))
            ss_tot = float(np.sum((c_in - c_in.mean()) ** 2))
            r2     = max(1.0 - ss_res / max(ss_tot, 1e-6), 0.0)
            return coef, r2 * inlier_ratio
        except Exception:
            coef   = np.polyfit(arr[:, 0], arr[:, 1], 1)
            pred   = np.polyval(coef, arr[:, 0])
            ss_res = np.sum((arr[:, 1] - pred) ** 2)
            ss_tot = np.sum((arr[:, 1] - arr[:, 1].mean()) ** 2)
            r2     = max(1.0 - ss_res / max(ss_tot, 1e-6), 0.0)
            return coef, float(r2)

    def _shaft_edges(self, prox: np.ndarray):
        """FIX #21: Restrict shaft edges to shaft zone (top 75%) + filter joint flare."""
        clean = self._largest_component(prox)
        h_p   = clean.shape[0]
        zone_lo = h_p // 6
        zone_hi = max(zone_lo + 10, int(h_p * 0.75))

        widths = []
        for row in range(zone_lo, zone_hi):
            cols = np.where(clean[row] > 0)[0]
            if len(cols) > 5:
                widths.append(int(cols.max() - cols.min()))
        if not widths:
            return None, None, 0.0, 0.0
        median_w = float(np.median(widths))
        max_w_ok = median_w * 1.5

        left_pts, right_pts = [], []
        for row in range(zone_lo, zone_hi):
            cols = np.where(clean[row] > 0)[0]
            if len(cols) > 5:
                w_row = int(cols.max() - cols.min())
                if w_row > max_w_ok:
                    continue
                left_pts.append([row, int(cols.min())])
                right_pts.append([row, int(cols.max())])

        lc, lr2 = self._fit_ransac(left_pts)
        rc, rr2 = self._fit_ransac(right_pts)
        return lc, rc, lr2, rr2

    # ═══ OPT 3: Radon-based View Classification ═══════════════════════════

    def _is_lateral_view(self, bone: np.ndarray) -> bool:
        """FIX #3, #28: Radon vertical detection. Shaft vertical → peak ≈ 0°/180°."""
        clean = self._largest_component(bone)

        dominant_ang   = 90.0
        dist_to_vert   = 90.0
        shaft_vertical = False
        try:
            theta         = np.linspace(0., 180., 36, endpoint=False)
            sinogram      = radon(clean.astype(float), theta=theta, circle=False)
            proj_energy   = sinogram.max(axis=0)
            dominant_ang  = float(theta[np.argmax(proj_energy)])
            dist_to_vert  = min(dominant_ang, 180.0 - dominant_ang)
            shaft_vertical = dist_to_vert < 25.0
        except Exception:
            pass

        widths = np.array([(clean[r] > 0).sum() for r in range(self.S)], dtype=float)
        smooth = uniform_filter1d(widths, size=15)
        lo, hi = self.S // 5, 4 * self.S // 5
        zone   = smooth[lo:hi]
        if zone.max() == 0:
            return True

        variation = (zone.max() - zone.min()) / zone.max()
        aspect = 1.0
        n, _, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        if n > 1:
            idx    = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            h_comp = float(stats[idx, cv2.CC_STAT_HEIGHT])
            w_comp = float(stats[idx, cv2.CC_STAT_WIDTH])
            aspect = h_comp / max(w_comp, 1.0)

        # FIX #28: Strong Radon signal overrides width variation
        if dist_to_vert < 15.0:
            return False   # Strongly vertical → AP
        if dist_to_vert > 75.0:
            return True    # Strongly horizontal → Lateral

        if shaft_vertical and aspect > 2.5 and variation < 0.45:
            return False
        if shaft_vertical and variation < 0.30:
            return False
        if (not shaft_vertical) and variation > 0.35:
            return True

        return not shaft_vertical

    # ═══ OPT 4: LoG Capitellum Detection ═══════════════════════════════════

    def _detect_capitellum_with_confidence(self, patch: np.ndarray):
        """FIX #15 v2, #4, #14: LoG in joint zone (upper 60% of patch), max_sigma=20, contrast scoring."""
        h, w      = patch.shape
        patch_enh = patch   # FIX #3: NO double CLAHE
        min_sigma = max(4, w // 40)
        max_sigma = min(max(min_sigma + 2, w // 18), 20)   # FIX #4: cap at 20px

        # FIX #15 v2: Joint zone in UPPER 60% of patch
        try:
            _, patch_bone = cv2.threshold(patch_enh, 0, 255,
                                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            widths = np.array([(patch_bone[r] > 0).sum() for r in range(h)],
                              dtype=float)
            smooth = uniform_filter1d(widths, size=max(5, h // 20))
            upper_end = int(h * 0.60)
            joint_y   = int(np.argmax(smooth[:upper_end])) if upper_end > 5 else h // 3
            joint_half = max(20, h // 6)
            y_lo       = max(h * 0.05, joint_y - joint_half)
            y_hi       = min(h * 0.85, joint_y + joint_half)
        except Exception:
            y_lo, y_hi = h * 0.10, h * 0.60

        try:
            patch_norm = patch_enh.astype(float) / 255.0
            blobs = blob_log(patch_norm,
                             min_sigma=min_sigma, max_sigma=max_sigma,
                             num_sigma=10, threshold=0.015, overlap=0.5)
            valid = [b for b in blobs
                     if y_lo < b[0] < y_hi
                     and w * 0.15 < b[1] < w * 0.85]
            if len(valid) > 0:
                def blob_score(b):
                    by, bx, bs = b
                    r       = max(int(bs * np.sqrt(2)), 3)
                    cy_i    = int(np.clip(by, 0, h - 1))
                    cx_i    = int(np.clip(bx, 0, w - 1))
                    rr, cc  = np.ogrid[:h, :w]
                    d2      = (rr - cy_i) ** 2 + (cc - cx_i) ** 2
                    inside  = d2 <= r ** 2
                    ring    = (d2 > r ** 2) & (d2 <= (r + 3) ** 2)
                    in_px   = patch_enh[inside]
                    rn_px   = patch_enh[ring]
                    if in_px.size == 0 or rn_px.size == 0:
                        return 0.0
                    inside_mean = float(in_px.mean()) / 255.0
                    ring_mean   = float(rn_px.mean()) / 255.0
                    contrast    = max(inside_mean - ring_mean, 0.0)
                    size_sc     = bs / max_sigma
                    return 0.60 * contrast + 0.25 * inside_mean + 0.15 * size_sc

                best       = max(valid, key=blob_score)
                by, bx, bs = best
                br         = max(int(bs * np.sqrt(2)), 5)
                # FIX #14: contrast-based confidence
                conf       = float(np.clip(blob_score(best), 0.05, 1.0))
                return (int(bx), int(by), br, conf)
        except Exception:
            pass

        # Fallback: HoughCircles
        blurred = cv2.GaussianBlur(patch_enh, (9, 9), 2)
        min_r   = max(8, w // 30)
        max_r   = min(w // 6, 25)
        for p2, conf in [(28, 0.55), (20, 0.40), (14, 0.25)]:
            circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2,
                                        minDist=min_r * 2, param1=50, param2=p2,
                                        minRadius=min_r, maxRadius=max_r)
            if circles is not None:
                circles = np.round(circles[0]).astype(int)
                circles = [c for c in circles
                           if y_lo < c[1] < y_hi
                           and w*0.15 < c[0] < w*0.85]
                if circles:
                    def score(c):
                        mask = np.zeros_like(patch_enh)
                        cv2.circle(mask, (c[0], c[1]), c[2], 255, -1)
                        px = patch_enh[mask > 0]
                        return float(px.mean()) if px.size > 0 else 0.0
                    best = max(circles, key=score)
                    return (int(best[0]), int(best[1]), int(best[2]), conf)

        return None

    def _detect_capitellum(self, patch: np.ndarray):
        """Backward-compat wrapper."""
        r = self._detect_capitellum_with_confidence(patch)
        if r is None:
            return None
        return r[:3]

    # ═══ Posterior Continuity (auto-Canny + Sobel) ══════════════════════════

    def _posterior_continuity(self, bone: np.ndarray, enh: np.ndarray,
                              frac_row: int, posterior_is_right: bool = True) -> float:
        """FIX #6: Auto-Canny adaptive + Sobel P40 inside bone mask only."""
        h  = bone.shape[0]
        lo = max(0, frac_row - h // 6)
        hi = min(h, frac_row + h // 6)

        zone_enh  = enh[lo:hi, :]
        zone_bone = bone[lo:hi, :]

        # Auto-Canny: adapt to median intensity
        v        = float(np.median(zone_enh))
        sigma_ac = 0.55
        lower    = int(max(5,   v * (1.0 - sigma_ac)))
        upper    = int(min(255, v * (1.0 + sigma_ac)))
        edges    = cv2.Canny(zone_enh, lower, upper)

        # Sobel: keep only strong gradients INSIDE bone mask
        gx       = cv2.Sobel(zone_enh, cv2.CV_32F, 1, 0, ksize=3)
        gy       = cv2.Sobel(zone_enh, cv2.CV_32F, 0, 1, ksize=3)
        mag      = np.sqrt(gx * gx + gy * gy)
        if mag.max() > 0:
            bone_grads = mag[zone_bone > 0]
            if bone_grads.size > 50:
                mag_thr = float(np.percentile(bone_grads, 40))
            else:
                mag_thr = float(np.percentile(mag, 50))
            strong  = (mag >= mag_thr).astype(np.uint8) * 255
            edges   = cv2.bitwise_and(edges, strong)

        # Cortex band ±14px
        clean       = self._largest_component(zone_bone)
        cortex_mask = np.zeros_like(clean)
        for row in range(clean.shape[0]):
            cols = np.where(clean[row] > 0)[0]
            if len(cols) > 3:
                edge_col = int(cols.max()) if posterior_is_right else int(cols.min())
                c_lo = max(0, edge_col - 14)
                c_hi = min(clean.shape[1], edge_col + 14)
                cortex_mask[row, c_lo:c_hi] = 255

        rows_data = []
        for row in range(clean.shape[0]):
            if cortex_mask[row].sum() > 0:
                has_edge = int((edges[row] & cortex_mask[row]).sum() > 0)
                rows_data.append(has_edge)

        if len(rows_data) < 5:
            post_cols = []
            full_clean = self._largest_component(bone)
            for row in range(lo, hi):
                cols = np.where(full_clean[row] > 0)[0]
                if len(cols) > 3:
                    edge = float(cols.max()) if posterior_is_right else float(cols.min())
                    post_cols.append(edge)
            if len(post_cols) < 5:
                return 0.5
            variation = float(np.std(np.diff(post_cols))) / self.S
            return float(np.exp(-variation * 12))

        continuity = float(np.mean(rows_data))
        max_gap = current_gap = 0
        for v in rows_data:
            if v == 0:
                current_gap += 1
                max_gap = max(max_gap, current_gap)
            else:
                current_gap = 0
        gap_penalty = float(np.exp(-max_gap / 3.0))
        return float(continuity * gap_penalty)

    # ═══ Common helpers ════════════════════════════════════════════════════

    def _largest_component(self, mask: np.ndarray) -> np.ndarray:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return mask
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return (labels == largest).astype(np.uint8) * 255

    def _fracture_row(self, bone: np.ndarray) -> int:
        """FIX #17 v2 + #24: Joint-based using full bone mask (not largest_component)."""
        widths = np.array([(bone[r] > 0).sum() for r in range(self.S)], dtype=float)
        smooth = uniform_filter1d(widths, size=15)

        lo_joint = int(self.S * 0.25)
        hi_joint = int(self.S * 0.80)
        joint_zone = smooth[lo_joint:hi_joint]

        if joint_zone.max() <= 0:
            return self.S // 2

        joint_row = lo_joint + int(np.argmax(joint_zone))
        offset    = int(self.S * 0.08)
        frac_row  = max(int(self.S * 0.18), joint_row - offset)
        frac_row  = min(frac_row, int(self.S * 0.55))
        return frac_row

    def _pick_anterior_edge(self, lc, rc, lr2, rr2, cap_result, frac_row):
        """Pick the shaft edge closer to capitellum (anterior side)."""
        if cap_result is None:
            if lc is None and rc is None: return None, 0.0
            if lc is None: return rc, rr2
            if rc is None: return lc, lr2
            return (lc, lr2) if lr2 >= rr2 else (rc, rr2)

        cx, cy, cr, _ = cap_result
        abs_cy = frac_row + cy
        candidates = []
        if lc is not None and lr2 >= 0.4:
            x_at = float(np.polyval(lc, abs_cy))
            candidates.append((lc, lr2, abs(x_at - cx)))
        if rc is not None and rr2 >= 0.4:
            x_at = float(np.polyval(rc, abs_cy))
            candidates.append((rc, rr2, abs(x_at - cx)))
        if not candidates:
            return None, 0.0
        # Prefer closer to capitellum (smaller distance) weighted by R²
        candidates.sort(key=lambda x: x[2] / max(x[1], 0.1))
        return candidates[0][0], candidates[0][1]

    def _ahl_ratio(self, enh: np.ndarray, prox: np.ndarray, frac_row: int):
        """FIX #13: Preserve cap_conf even when shaft fit fails."""
        lc, rc, lr2, rr2 = self._shaft_edges(prox)
        cap_result = self._detect_capitellum_with_confidence(enh[frac_row:, :])
        if cap_result is None:
            return 0.0, 0.0

        cx, cy, cr, cap_conf = cap_result   # FIX #13: extract FIRST

        chosen_coef, _ = self._pick_anterior_edge(lc, rc, lr2, rr2, cap_result, frac_row)
        if chosen_coef is None:
            return 0.0, float(cap_conf)   # FIX #13: keep cap_conf alive

        ahl_x = float(np.polyval(chosen_coef, frac_row + cy))
        ratio = (ahl_x - cx) / max(cr, 1)
        if abs(ratio) > 2.0:
            return float(np.sign(ratio) * 2.0), float(cap_conf * 0.3)
        return float(np.clip(ratio, -3.0, 3.0)), float(cap_conf)

    def _displacement(self, prox: np.ndarray, dist: np.ndarray) -> float:
        def cx(m):
            M = cv2.moments(self._largest_component(m))
            return M['m10'] / M['m00'] if M['m00'] > 0 else None
        px, dx = cx(prox), cx(dist)
        if px is None or dx is None:
            return 0.0
        return float(abs(dx - px) / self.S)

    def _angulation(self, prox: np.ndarray, dist: np.ndarray) -> float:
        """FIX #32: d2 axis on top 25% of dist (immediate distal fragment only)."""
        def axis_direction(mask, row_start_frac=0.0, row_end_frac=1.0):
            clean  = self._largest_component(mask)
            h      = clean.shape[0]
            pts    = []
            for r in range(int(h * row_start_frac), int(h * row_end_frac)):
                cols = np.where(clean[r] > 0)[0]
                if len(cols) > 3:
                    pts.append([r, float(cols.mean())])
            if len(pts) < 10:
                return None
            arr  = np.array(pts)
            coef = np.polyfit(arr[:, 0], arr[:, 1], 1)
            v    = np.array([1.0, coef[0]])
            return v / np.linalg.norm(v)

        d1 = axis_direction(prox, 0.0,  0.85)
        d2 = axis_direction(dist, 0.05, 0.30)   # FIX #32: tighten to top 25%
        if d1 is None or d2 is None:
            return 0.0
        cos_a = float(np.clip(np.abs(np.dot(d1, d2)), 0.0, 1.0))
        return min(float(np.degrees(np.arccos(cos_a))), 60.0)   # cap 60° (Fix #4 ang)


print('GeometricGartlandAnalyzer v8 ✓  (32 fixes applied)')

# %% [markdown]
# ## 2. Gartland Grader v8 — Clean 3-rule logic (Skaggs & Flynn 2010)

# %%
_FEATURE_COLS  = ['displacement', 'angulation_deg', 'ahl_ratio',
                  'posterior_continuity', 'capitellum_confidence',
                  'disp_x_ang', 'ahl_x_cap']
_ml_pipeline   = None


def _make_feature_row(d, ang, ahl, post, cap_conf):
    return {
        'displacement':          d,
        'angulation_deg':        ang,
        'ahl_ratio':             ahl,
        'posterior_continuity':  post,
        'capitellum_confidence': cap_conf,
        'disp_x_ang':            d * ang / 60.0,
        'ahl_x_cap':             ahl * cap_conf,
    }


def gartland_grade(m: GeometricMetrics, use_ml: bool = False) -> dict:
    """
    Clean 3-rule logic from medical literature (Skaggs & Flynn 2010).
    """
    d        = m.displacement
    ang      = m.angulation_deg
    ahl      = m.ahl_ratio
    post     = m.posterior_continuity
    cap_conf = m.capitellum_confidence

    d_score   = min(d   / 0.50, 1.0)
    ang_score = min(ang / 20.0, 1.0)
    ahl_score = max(0.0, min(-ahl / 1.0, 1.0)) * (cap_conf if cap_conf > 0.3 else 0.0)
    severity  = round(0.50 * d_score + 0.30 * ang_score + 0.20 * ahl_score, 4)

    # AP path
    if not m.is_lateral:
        if d < 0.10:    grade, conf = 1, 'low'
        elif d < 0.30:  grade, conf = 2, 'low'
        else:           grade, conf = 3, 'low'
        return {
            'grade': grade, 'label': GARTLAND_LABELS[grade],
            'confidence': conf, 'reliable': False, 'is_lateral': False,
            'severity_score': round(min(d / 0.50, 1.0), 4),
            'displacement': round(d, 4), 'angulation_deg': 0.0,
            'ahl_ratio': 0.0, 'posterior_continuity': 0.5,
            'capitellum_confidence': 0.0,
        }

    # ML path
    if use_ml and _ml_pipeline is not None:
        row_dict = _make_feature_row(d, ang, ahl, post, cap_conf)
        X        = pd.DataFrame([row_dict])[_FEATURE_COLS].fillna(0).values
        grade    = int(_ml_pipeline.predict(X)[0])
        proba    = _ml_pipeline.predict_proba(X)[0]
        max_p    = float(proba.max())
        conf     = 'high' if max_p > 0.70 else ('medium' if max_p > 0.50 else 'low')
        return {
            'grade': grade, 'label': GARTLAND_LABELS[grade],
            'confidence': conf, 'reliable': True, 'is_lateral': True,
            'severity_score': severity,
            'displacement': round(d, 4), 'angulation_deg': round(ang, 4),
            'ahl_ratio': round(ahl, 4), 'posterior_continuity': round(post, 4),
            'capitellum_confidence': round(cap_conf, 3),
        }

    # Rule-based: 3 clinical rules
    cap_reliable  = cap_conf > 0.3
    ahl_reliable  = cap_reliable and abs(ahl) > 0.05 and -1.5 < ahl
    post_reliable = (0.05 < post < 0.95) or (post >= 0.95 and d < 0.10)

    if d == 0.0 and ang == 0.0:
        return {
            'grade': 1, 'label': GARTLAND_LABELS[1],
            'confidence': 'low', 'reliable': False, 'is_lateral': True,
            'severity_score': severity,
            'displacement': 0.0, 'angulation_deg': 0.0,
            'ahl_ratio': 0.0, 'posterior_continuity': round(post, 4),
            'capitellum_confidence': round(cap_conf, 3),
        }

    # ─── RULE 1 — G3: any severe signal (with supporting requirement) ────
    severe_signals = []
    if d > 0.50:                                   severe_signals.append('disp>50%')
    if ang > 30.0:                                 severe_signals.append('ang>30')
    elif ang > 20.0 and (d > 0.10 or (ahl_reliable and ahl < -0.33)):
        severe_signals.append('ang>20+sup')
    if (cap_conf > 0.5 and ahl_reliable and ahl < -0.66
            and (d > 0.05 or ang > 5.0)):
        severe_signals.append('AHL+sup')
    if post_reliable and post < 0.20 and (d > 0.05 or ang > 5.0):
        severe_signals.append('post+sup')

    if len(severe_signals) >= 1:
        if len(severe_signals) >= 2: conf = 'high'
        else:                         conf = 'medium'
        return {
            'grade': 3, 'label': GARTLAND_LABELS[3],
            'confidence': conf, 'reliable': True, 'is_lateral': True,
            'severity_score': severity,
            'displacement': round(d, 4), 'angulation_deg': round(ang, 4),
            'ahl_ratio': round(ahl, 4), 'posterior_continuity': round(post, 4),
            'capitellum_confidence': round(cap_conf, 3),
        }

    # ─── RULE 2 — G1: all clean ─────────────────────────────────────────
    is_clean = (
        d   < 0.05
        and ang < 10.0
        and (not ahl_reliable or abs(ahl) < 0.33)
        and (not post_reliable or post > 0.60)
    )
    if is_clean:
        clean_count = sum([d<0.03, ang<5.0,
                           (not ahl_reliable) or abs(ahl)<0.15,
                           (not post_reliable) or post>0.80])
        if clean_count >= 3: conf = 'high'
        elif clean_count == 2: conf = 'medium'
        else:                  conf = 'low'
        return {
            'grade': 1, 'label': GARTLAND_LABELS[1],
            'confidence': conf, 'reliable': True, 'is_lateral': True,
            'severity_score': severity,
            'displacement': round(d, 4), 'angulation_deg': round(ang, 4),
            'ahl_ratio': round(ahl, 4), 'posterior_continuity': round(post, 4),
            'capitellum_confidence': round(cap_conf, 3),
        }

    # ─── RULE 3 — G2: everything else (partial displacement) ────────────
    g2_clear = (
        (0.05 <= d < 0.30) or
        (10.0 <= ang < 20.0) or
        (ahl_reliable and -0.66 < ahl < -0.20)
    )
    conf = 'medium' if g2_clear else 'low'
    return {
        'grade': 2, 'label': GARTLAND_LABELS[2],
        'confidence': conf, 'reliable': True, 'is_lateral': True,
        'severity_score': severity,
        'displacement': round(d, 4), 'angulation_deg': round(ang, 4),
        'ahl_ratio': round(ahl, 4), 'posterior_continuity': round(post, 4),
        'capitellum_confidence': round(cap_conf, 3),
    }


print('Gartland grader v8 ✓  (clean 3-rule, Skaggs & Flynn 2010)')

# %% [markdown]
# ## 3. Full Pipeline — Detect + Grade

# %%
det_model = YOLO(str(BEST_PT))
analyzer  = GeometricGartlandAnalyzer(roi_size=512)

PAD      = 0.12
CONF_THR = 0.25
USE_ML   = False

test_imgs = sorted((DATA_ROOT / 'test' / 'images').glob('*.[jp][pn]g'))
print(f'Test images: {len(test_imgs)}')

rows = []
for img_path in tqdm(test_imgs, desc='Grading v8'):
    raw     = np.fromfile(str(img_path), dtype=np.uint8)
    img_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img_bgr is None:
        continue

    H, W    = img_bgr.shape[:2]
    det_res = det_model(img_bgr, verbose=False, conf=CONF_THR, iou=0.45)
    boxes   = det_res[0].boxes

    if len(boxes) == 0:
        rows.append({'image': img_path.name, 'grade': 'no_fracture',
                     'label': '-', 'confidence': '-', 'reliable': False,
                     'severity_score': 0, 'det_conf': 0,
                     'displacement': 0, 'angulation_deg': 0,
                     'ahl_ratio': 0, 'posterior_continuity': 0,
                     'capitellum_confidence': 0.0})
        continue

    best_box        = max(boxes, key=lambda b: float(b.conf[0]))
    x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)

    # FIX #31: PAD relative to bbox, compute YOLO frac_row hint
    bw, bh = (x2 - x1), (y2 - y1)
    px, py = int(PAD * bw), int(PAD * bh)
    x1c = max(0, x1 - px); y1c = max(0, y1 - py)
    x2c = min(W, x2 + px); y2c = min(H, y2 + py)

    roi_bgr = img_bgr[y1c:y2c, x1c:x2c]

    yolo_cy_in_orig = (y1 + y2) / 2.0
    yolo_cy_in_roi  = yolo_cy_in_orig - y1c
    roi_h           = max(1, y2c - y1c)
    yolo_frac_row   = int(yolo_cy_in_roi / roi_h * analyzer.S)

    metrics = analyzer.analyze(roi_bgr, yolo_frac_row=yolo_frac_row)
    result  = gartland_grade(metrics, use_ml=USE_ML)

    rows.append({'image': img_path.name,
                 'det_conf': round(float(best_box.conf[0]), 4),
                 **result})

CSV_PATH = OUT_DIR / 'gartland_geometric_v8.csv'
with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

df         = pd.read_csv(CSV_PATH, encoding='utf-8')
grade_rows = df[df['grade'] != 'no_fracture'].copy()
grade_rows['grade'] = grade_rows['grade'].astype(int)

cnt   = Counter(grade_rows['grade'].tolist())
total = sum(cnt.values())
print(f'\nSaved {len(rows)} results -> {CSV_PATH}')
print(f'\nPhân bố Gartland v8 (n={total}):')
for g in [1, 2, 3]:
    n = cnt.get(g, 0)
    print(f'  Grade {g}: {n:4d}  ({n/max(total,1)*100:5.1f}%)')

# %% [markdown]
# ## 4. Kết quả & Phân phối

# %%
df         = pd.read_csv(CSV_PATH, encoding='utf-8')
grade_rows = df[df['grade'] != 'no_fracture'].copy()
grade_rows['grade'] = grade_rows['grade'].astype(int)

print(df.head(10).to_string(index=False))
print(f'\n── Phân bố Gartland (n={len(grade_rows)}) ──')
for g in [1, 2, 3]:
    n = (grade_rows['grade'] == g).sum()
    print(f'  Grade {g}: {n:4d}  ({n/max(len(grade_rows),1)*100:5.1f}%)')
print(f'  No detect: {len(df) - len(grade_rows)}')

print(f'\n── Confidence ──')
print(grade_rows['confidence'].value_counts().to_string())

print(f'\n── Feature stats per grade ──')
for col in ['displacement', 'angulation_deg', 'ahl_ratio', 'posterior_continuity', 'capitellum_confidence']:
    sub = grade_rows.groupby('grade')[col]
    for g in [1, 2, 3]:
        if g in sub.groups:
            v = sub.get_group(g)
            print(f'  Grade {g} {col:25s}: {v.mean():.3f} ± {v.std():.3f}')

# %% [markdown]
# ## 5. Visualize Distributions

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# 1. Gartland distribution
ax = axes[0, 0]
vals = [(grade_rows['grade'] == g).sum() for g in [1, 2, 3]]
bars = ax.bar(['Grade I', 'Grade II', 'Grade III'], vals,
               color=[GRADE_COLORS[g] for g in [1, 2, 3]], edgecolor='black')
ax.set_title('Gartland Distribution v8', fontweight='bold')
ax.set_ylabel('Count')
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.3, str(v),
            ha='center', fontweight='bold')

# 2. Displacement
ax = axes[0, 1]
for g, c in GRADE_COLORS.items():
    sub = grade_rows[grade_rows['grade'] == g]['displacement']
    if len(sub):
        ax.hist(sub, bins=15, alpha=0.6, color=c, label=f'Grade {g}', edgecolor='none')
ax.axvline(0.08, color='k', linestyle='--', lw=1, label='I|II')
ax.axvline(0.25, color='k', linestyle=':',  lw=1, label='II|III')
ax.set_title('Fragment Displacement', fontweight='bold')
ax.set_xlabel('Displacement (normalized)')
ax.legend(fontsize=8)

# 3. Angulation
ax = axes[0, 2]
for g, c in GRADE_COLORS.items():
    sub = grade_rows[grade_rows['grade'] == g]['angulation_deg']
    if len(sub):
        ax.hist(sub, bins=15, alpha=0.6, color=c, label=f'Grade {g}', edgecolor='none')
ax.axvline(8,  color='k', linestyle='--', lw=1, label='I|II')
ax.axvline(15, color='k', linestyle=':',  lw=1, label='II|III')
ax.set_title('Angulation (degrees)', fontweight='bold')
ax.set_xlabel('Angulation (°)')
ax.legend(fontsize=8)

# 4. AHL ratio
ax = axes[1, 0]
cap_rows = grade_rows[grade_rows['capitellum_confidence'].astype(float) > 0.3]
for g, c in GRADE_COLORS.items():
    sub = cap_rows[cap_rows['grade'] == g]['ahl_ratio']
    if len(sub):
        ax.hist(sub, bins=15, alpha=0.6, color=c, label=f'Grade {g}', edgecolor='none')
ax.axvline(-0.33, color='k', linestyle='--', lw=1, label='anterior 1/3')
ax.set_title(f'AHL Ratio  (cap detected n={len(cap_rows)})',
             fontweight='bold', fontsize=9)
ax.set_xlabel('AHL ratio (neg = anterior to capitellum)')
ax.legend(fontsize=8)

# 5. Posterior continuity
ax = axes[1, 1]
for g, c in GRADE_COLORS.items():
    sub = grade_rows[grade_rows['grade'] == g]['posterior_continuity']
    if len(sub):
        ax.hist(sub, bins=15, alpha=0.6, color=c, label=f'Grade {g}', edgecolor='none')
ax.axvline(0.7, color='k', linestyle='--', lw=1, label='intact threshold')
ax.set_title('Posterior Cortex Continuity  [Canny v8]', fontweight='bold')
ax.set_xlabel('Continuity score (1 = intact)')
ax.legend(fontsize=8)

# 6. Severity
ax = axes[1, 2]
for g, c in GRADE_COLORS.items():
    sub = grade_rows[grade_rows['grade'] == g]['severity_score']
    if len(sub):
        ax.hist(sub, bins=15, alpha=0.6, color=c, label=f'Grade {g}', edgecolor='none')
ax.set_title('Composite Severity Score', fontweight='bold')
ax.set_xlabel('Score (0=minimal, 1=severe)')
ax.legend(fontsize=8)

plt.suptitle('Geometric Gartland v8 — Feature Distributions', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'geometric_distributions_v8.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ---
# # ══ VISUALIZATION CELLS ══

# %% [markdown]
# ## VIS-0. Helper Functions

# %%
def load_roi(img_name: str):
    """Load original image + return (img_bgr, roi_bgr) using YOLO bbox + PAD."""
    img_path = DATA_ROOT / 'test' / 'images' / img_name
    raw      = np.fromfile(str(img_path), dtype=np.uint8)
    img_bgr  = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None, None
    H, W    = img_bgr.shape[:2]
    res     = det_model(img_bgr, verbose=False, conf=CONF_THR)
    boxes   = res[0].boxes
    if len(boxes) == 0:
        return img_bgr, None
    best    = max(boxes, key=lambda b: float(b.conf[0]))
    x1, y1, x2, y2 = best.xyxy[0].cpu().numpy().astype(int)
    bw, bh = (x2 - x1), (y2 - y1)
    px, py = int(PAD * bw), int(PAD * bh)
    x1c = max(0, x1 - px); y1c = max(0, y1 - py)
    x2c = min(W, x2 + px); y2c = min(H, y2 + py)
    return img_bgr, img_bgr[y1c:y2c, x1c:x2c]


def mask_overlay(gray, mask, color=(255, 200, 0), alpha=0.45):
    """Overlay binary mask on grayscale image with color tint."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    overlay = rgb.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(rgb, 1 - alpha, overlay, alpha, 0)


def segment_bone_v7(img):
    """v7 single-Otsu bone segmentation for comparison."""
    _, body = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, k)
    px   = img[body > 0]
    if px.size == 0:
        return body
    bone = ((img >= np.percentile(px, 60)) & (body > 0)).astype(np.uint8) * 255
    k5   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bone = cv2.morphologyEx(bone, cv2.MORPH_OPEN,  k5)
    bone = cv2.morphologyEx(bone, cv2.MORPH_CLOSE, k5)
    return bone


def pick_samples(n_per_grade: int = 2):
    """Pick n samples per grade for visualization (random seed=42)."""
    import random
    random.seed(42)
    out = []
    for g in [1, 2, 3]:
        pool = grade_rows[grade_rows['grade'] == g]['image'].tolist()
        out += random.sample(pool, min(n_per_grade, len(pool)))
    return out


# %% [markdown]
# ## VIS-7. Bone Segmentation: v7 Otsu vs v8 Multi-Otsu

# %%
samples_vis7 = pick_samples(1)
fig, axes = plt.subplots(len(samples_vis7), 5, figsize=(20, 4*len(samples_vis7)))
if len(samples_vis7) == 1:
    axes = axes.reshape(1, -1)

for ri, img_name in enumerate(samples_vis7):
    img_bgr, roi_bgr = load_roi(img_name)
    if roi_bgr is None:
        continue
    roi  = cv2.resize(roi_bgr, (analyzer.S, analyzer.S))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    enh  = analyzer.clahe.apply(gray)

    b_v7 = segment_bone_v7(enh)
    b_v8 = analyzer._segment_bone(enh)

    axes[ri, 0].imshow(roi); axes[ri, 0].set_title('Original ROI (resize)', fontsize=9)
    axes[ri, 1].imshow(enh, cmap='gray'); axes[ri, 1].set_title('CLAHE', fontsize=9)
    axes[ri, 2].imshow(mask_overlay(enh, b_v7, (220, 180, 0))); axes[ri, 2].set_title(f'v7 Otsu+%ile  [{(b_v7>0).sum()/(analyzer.S**2)*100:.1f}%]', fontsize=9)
    axes[ri, 3].imshow(mask_overlay(enh, b_v8, (50, 230, 80))); axes[ri, 3].set_title(f'v8 Multi-Otsu+Adaptive  [{(b_v8>0).sum()/(analyzer.S**2)*100:.1f}%]', fontsize=9)
    gain = ((b_v8 > 0) & (b_v7 == 0)).astype(np.uint8) * 255
    axes[ri, 4].imshow(mask_overlay(enh, gain, (50, 230, 80))); axes[ri, 4].set_title('v8 Gain (green)', fontsize=9)
    for j in range(5):
        axes[ri, j].axis('off')

plt.suptitle('Bone Segmentation: v7 (Otsu single) vs v8 (Multi-Otsu + Adaptive)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'vis7_bone_segmentation.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## VIS-8. RANSAC vs Polyfit: AHL Line Fitting

# %%
def ransac_polyfit_compare(prox_bone, enh_full, frac_row, S):
    """Return dict for left/right shaft edges: polyfit vs RANSAC + inlier mask."""
    clean = analyzer._largest_component(prox_bone)
    results = {}
    for side, get_col in [('left', np.min), ('right', np.max)]:
        pts = []
        for row in range(clean.shape[0] // 4, clean.shape[0]):
            cols = np.where(clean[row] > 0)[0]
            if len(cols) > 5:
                pts.append([row, int(get_col(cols))])
        if len(pts) < 10:
            results[side] = {'pts': np.array([]), 'polyfit': None, 'ransac': None, 'inlier': None}
            continue
        arr = np.array(pts, dtype=float)
        cp  = np.polyfit(arr[:, 0], arr[:, 1], 1)
        cr, _ = analyzer._fit_ransac(pts)
        inlier = None
        try:
            r = RANSACRegressor(min_samples=0.5, residual_threshold=3.0,
                                max_trials=100, random_state=42)
            r.fit(arr[:, 0].reshape(-1, 1), arr[:, 1])
            inlier = r.inlier_mask_
        except Exception:
            pass
        results[side] = {'pts': arr, 'polyfit': cp, 'ransac': cr, 'inlier': inlier}
    return results


samples_vis8 = pick_samples(2)[:4]
fig, axes = plt.subplots(len(samples_vis8), 2, figsize=(10, 5*len(samples_vis8)))
if len(samples_vis8) == 1:
    axes = axes.reshape(1, -1)

for ri, img_name in enumerate(samples_vis8):
    _, roi_bgr = load_roi(img_name)
    if roi_bgr is None: continue
    roi  = cv2.resize(roi_bgr, (analyzer.S, analyzer.S))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    enh  = analyzer.clahe.apply(gray)
    bone = analyzer._segment_bone(enh)
    frac_row = analyzer._fracture_row(bone)
    prox_b   = bone[:frac_row, :]
    cmp      = ransac_polyfit_compare(prox_b, enh, frac_row, analyzer.S)

    for ci, method in enumerate(['polyfit', 'ransac']):
        ax = axes[ri, ci]
        vis = cv2.cvtColor(enh, cv2.COLOR_GRAY2RGB)
        cv2.line(vis, (0, frac_row), (analyzer.S, frac_row), (0, 255, 255), 1)
        for side, side_data in cmp.items():
            coef = side_data[method] if method != 'ransac' else side_data['ransac']
            if coef is None: continue
            x0 = int(np.clip(np.polyval(coef, 0),         0, analyzer.S))
            x1 = int(np.clip(np.polyval(coef, analyzer.S), 0, analyzer.S))
            color = (0, 200, 255) if method == 'polyfit' else (255, 100, 0)
            cv2.line(vis, (x0, 0), (x1, analyzer.S), color, 2)
            # Plot inlier vs outlier points
            if method == 'ransac' and side_data['inlier'] is not None:
                inl = side_data['inlier']
                for i, (row_pt, col_pt) in enumerate(side_data['pts']):
                    color_pt = (0, 220, 0) if inl[i] else (220, 0, 0)
                    cv2.circle(vis, (int(col_pt), int(row_pt)), 2, color_pt, -1)
        ax.imshow(vis)
        ax.set_title(f'{method.upper()} — {img_name}', fontsize=8)
        ax.axis('off')

# Legend
axes[0, 0].set_title(f'polyfit (OLS) — bị kéo bởi outlier', fontsize=9, fontweight='bold')
axes[0, 1].set_title(f'RANSAC — loại bỏ outlier', fontsize=9, fontweight='bold')

handles = [
    Line2D([0],[0], color=(0,200/255,1), lw=2, label='polyfit line'),
    Line2D([0],[0], color=(1,100/255,0), lw=2, label='RANSAC line'),
    Line2D([0],[0], marker='o', color=(0,220/255,0), lw=0, markersize=5, label='RANSAC inlier'),
    Line2D([0],[0], marker='o', color=(220/255,0,0), lw=0, markersize=5, label='RANSAC outlier'),
]
fig.legend(handles=handles, loc='upper right', fontsize=8)

plt.suptitle('AHL Fitting: RANSAC vs Polyfit', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'vis8_ransac_polyfit.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## VIS-9. Capitellum Detection Gallery

# %%
cap_df = grade_rows.copy()
cap_df['cap_f'] = cap_df['capitellum_confidence'].astype(float)
cap_df = cap_df.sort_values('cap_f', ascending=False).head(16)

n_show = len(cap_df)
n_cols_cap = 4
n_rows_cap = (n_show + n_cols_cap - 1) // n_cols_cap
fig, axes = plt.subplots(n_rows_cap, n_cols_cap,
                          figsize=(5 * n_cols_cap, 5 * n_rows_cap),
                          gridspec_kw={'wspace': 0.05, 'hspace': 0.35})
axes_flat = axes.flatten()

for idx, (_, row_data) in enumerate(cap_df.iterrows()):
    ax       = axes_flat[idx]
    img_name = row_data['image']
    cap_conf = float(row_data['cap_f'])
    g        = int(row_data['grade'])

    _, roi_bgr = load_roi(img_name)
    if roi_bgr is None:
        ax.axis('off'); continue
    roi   = cv2.resize(roi_bgr, (analyzer.S, analyzer.S))
    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    enh   = analyzer.clahe.apply(gray)
    bone  = analyzer._segment_bone(enh)
    fr    = analyzer._fracture_row(bone)
    cap   = analyzer._detect_capitellum_with_confidence(enh[fr:, :])
    vis   = cv2.cvtColor(enh, cv2.COLOR_GRAY2RGB)
    cv2.line(vis, (0, fr), (analyzer.S, fr), (0, 255, 255), 1)

    if cap is not None:
        cx_r, cy_r, cr_r, cf_r = cap
        color = (255, 215, 0) if cf_r >= 0.65 else ((0, 255, 255) if cf_r >= 0.30 else (255, 0, 0))
        cv2.circle(vis, (cx_r, cy_r + fr), cr_r, color, 2)
        cv2.drawMarker(vis, (cx_r, cy_r + fr), color, cv2.MARKER_CROSS, 12, 2)

    ax.imshow(vis)
    border_color = GRADE_COLORS[g]
    for spine in ax.spines.values():
        spine.set_edgecolor(border_color); spine.set_linewidth(3)
    ax.set_title(f'G{g}  conf={cap_conf:.2f}\n{img_name[:20]}', fontsize=7,
                 color=GRADE_COLORS[g], fontweight='bold')
    ax.axis('off')

for idx_show in range(n_show, len(axes_flat)):
    axes_flat[idx_show].axis('off')

legend_cap = [
    mpatches.Patch(color='gold',  label='LoG high (conf≥0.65)'),
    mpatches.Patch(color='cyan',  label='HoughCircles (conf≥0.30)'),
    mpatches.Patch(color='red',   label='Blob fallback (conf<0.30)'),
]
fig.legend(handles=legend_cap, loc='lower center', ncol=3, fontsize=9)
plt.suptitle('Capitellum Detection Gallery (sorted by confidence ↓)', fontsize=13, fontweight='bold')
plt.savefig(OUT_DIR / 'vis9_capitellum_gallery.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## VIS-10. Posterior Cortex: Canny + Gap Analysis

# %%
def draw_posterior_debug(bone, enh, frac_row, S, posterior_is_right=True):
    """4-panel: bone zone | Canny | cortex band | gap map + score"""
    h  = bone.shape[0]
    lo = max(0, frac_row - h // 6)
    hi = min(h, frac_row + h // 6)

    z_enh   = enh[lo:hi, :]
    z_bone  = bone[lo:hi, :]
    v_med   = float(np.median(z_enh))
    lower_c = int(max(5,   v_med * 0.45))
    upper_c = int(min(255, v_med * 1.55))
    edges   = cv2.Canny(z_enh, lower_c, upper_c)
    gx      = cv2.Sobel(z_enh, cv2.CV_32F, 1, 0, ksize=3)
    gy      = cv2.Sobel(z_enh, cv2.CV_32F, 0, 1, ksize=3)
    mag     = np.sqrt(gx * gx + gy * gy)
    if mag.max() > 0:
        bone_grads = mag[z_bone > 0]
        if bone_grads.size > 50:
            mt = float(np.percentile(bone_grads, 40))
        else:
            mt = float(np.percentile(mag, 50))
        strong = (mag >= mt).astype(np.uint8) * 255
        edges  = cv2.bitwise_and(edges, strong)
    clean   = analyzer._largest_component(z_bone)

    cortex_mask = np.zeros_like(clean)
    for row in range(clean.shape[0]):
        cols = np.where(clean[row] > 0)[0]
        if len(cols) > 3:
            ec   = int(cols.max()) if posterior_is_right else int(cols.min())
            cortex_mask[row, max(0, ec-14):min(clean.shape[1], ec+14)] = 255

    rows_data = []
    for row in range(clean.shape[0]):
        if cortex_mask[row].sum() > 0:
            rows_data.append(int((edges[row] & cortex_mask[row]).sum() > 0))

    max_gap = current_gap = 0
    for v in rows_data:
        if v == 0:
            current_gap += 1
            max_gap = max(max_gap, current_gap)
        else:
            current_gap = 0
    cont = float(np.mean(rows_data)) if rows_data else 0.5

    p1 = mask_overlay(z_enh, z_bone, [30, 200, 255])
    p2 = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    p3 = mask_overlay(z_enh, cortex_mask, [0, 220, 0], alpha=0.55)
    p4 = cv2.cvtColor(z_enh, cv2.COLOR_GRAY2RGB)
    for row in range(clean.shape[0]):
        if cortex_mask[row].sum() > 0:
            has_edge = (edges[row] & cortex_mask[row]).sum() > 0
            col = (0, 220, 0) if has_edge else (220, 0, 0)
            cv2.line(p4, (0, row), (p4.shape[1], row), col, 1)
    return p1, p2, p3, p4, cont, max_gap


samples_vis10 = pick_samples(1)
fig, axes = plt.subplots(len(samples_vis10), 4, figsize=(16, 4 * len(samples_vis10)))
if len(samples_vis10) == 1:
    axes = axes.reshape(1, -1)
for ri, img_name in enumerate(samples_vis10):
    _, roi_bgr = load_roi(img_name)
    if roi_bgr is None: continue
    roi  = cv2.resize(roi_bgr, (analyzer.S, analyzer.S))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    enh  = analyzer.clahe.apply(gray)
    bone = analyzer._segment_bone(enh)
    fr   = analyzer._fracture_row(bone)
    p1, p2, p3, p4, cont, gap = draw_posterior_debug(bone, enh, fr, analyzer.S)
    titles = ['Bone zone', 'Canny edges', 'Cortex band (green)', 'Gap map  (green=intact, red=breach)']
    for ci, (img, t) in enumerate(zip([p1, p2, p3, p4], titles)):
        axes[ri, ci].imshow(img)
        axes[ri, ci].set_title(t, fontsize=9)
        axes[ri, ci].axis('off')

plt.suptitle('Posterior Cortex: Canny Edge + Gap Analysis', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'vis10_posterior_canny.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## VIS-11. Radon Transform — View Classification

# %%
samples_vis11 = pick_samples(2)[:4]
fig, axes = plt.subplots(len(samples_vis11), 3, figsize=(14, 4 * len(samples_vis11)))
if len(samples_vis11) == 1:
    axes = axes.reshape(1, -1)

for ri, img_name in enumerate(samples_vis11):
    _, roi_bgr = load_roi(img_name)
    if roi_bgr is None: continue
    roi  = cv2.resize(roi_bgr, (analyzer.S, analyzer.S))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    enh  = analyzer.clahe.apply(gray)
    bone = analyzer._segment_bone(enh)
    clean = analyzer._largest_component(bone)
    is_lat_pred = analyzer._is_lateral_view(bone)

    try:
        theta    = np.linspace(0., 180., 36, endpoint=False)
        sinogram = radon(clean.astype(float), theta=theta, circle=False)
        energy   = sinogram.max(axis=0)
        dom_ang  = float(theta[np.argmax(energy)])
        is_ap    = (dom_ang <= 25.0) or (dom_ang >= 155.0)
        pred_view = 'AP' if is_ap else 'Lateral'

        axes[ri, 0].imshow(clean, cmap='gray')
        axes[ri, 0].set_ylabel(f'{img_name[:18]}\nPred={pred_view}',
                                fontweight='bold', fontsize=9)
        axes[ri, 0].axis('off')

        axes[ri, 1].imshow(sinogram, aspect='auto', cmap='hot',
                            extent=[0, 180, sinogram.shape[0], 0])
        axes[ri, 1].set_xlabel('Angle (°)')
        axes[ri, 1].axvline(dom_ang, color='cyan', lw=1.5, linestyle='--')
        axes[ri, 1].tick_params(labelsize=7)

        axes[ri, 2].plot(theta, energy, 'b-', lw=2)
        axes[ri, 2].axvline(dom_ang, color='red', lw=2, linestyle='--',
                             label=f'Peak={dom_ang:.0f}° → {pred_view}')
        axes[ri, 2].axvspan(0, 25, alpha=0.12, color='red', label='AP zone (vertical)')
        axes[ri, 2].axvspan(155, 180, alpha=0.12, color='red')
        axes[ri, 2].set_xlabel('Angle (°)')
        axes[ri, 2].set_ylabel('Max projection energy')
        axes[ri, 2].legend(fontsize=8)
        axes[ri, 2].tick_params(labelsize=8)
    except Exception:
        pass

plt.suptitle('Radon Transform — View Classification (AP vs Lateral)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'vis11_radon_view.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## VIS-12. Feature Separability Analysis

# %%
lat_df = grade_rows[(grade_rows['is_lateral'] == True)].copy()
for c in ['displacement','angulation_deg','ahl_ratio','posterior_continuity','capitellum_confidence']:
    lat_df[c] = lat_df[c].astype(float)
lat_df = lat_df.dropna(subset=['displacement','angulation_deg','ahl_ratio','posterior_continuity'])

fig = plt.figure(figsize=(20, 12))
gs  = fig.add_gridspec(2, 4, hspace=0.40, wspace=0.32)

FEAT_INFO = [
    ('displacement',        'Displacement (0→1)',         [0.08, 0.25]),
    ('angulation_deg',      'Angulation (°)',             [8.0, 15.0]),
    ('ahl_ratio',           'AHL ratio',                  [-0.33, -0.66]),
    ('posterior_continuity','Posterior continuity (0→1)', [0.7, 0.35]),
]

for ci, (feat, label, thresholds) in enumerate(FEAT_INFO):
    ax = fig.add_subplot(gs[0, ci])
    data_per_g = [lat_df[lat_df['grade'] == g][feat].dropna().values for g in [1, 2, 3]]
    parts = ax.violinplot(data_per_g, positions=[1, 2, 3], showmedians=True, showextrema=True)
    for i, (pc, g) in enumerate(zip(parts['bodies'], [1, 2, 3])):
        pc.set_facecolor(GRADE_COLORS[g])
        pc.set_alpha(0.7)
    for thr in thresholds:
        ax.axhline(thr, color='k', linestyle='--', lw=0.8, alpha=0.6)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(['G I', 'G II', 'G III'])
    ax.set_title(label, fontweight='bold', fontsize=9)
    ax.tick_params(labelsize=8)

ax = fig.add_subplot(gs[1, 0:2])
for g in [1, 2, 3]:
    sub = lat_df[lat_df['grade'] == g]
    ax.scatter(sub['displacement'], sub['angulation_deg'],
               c=GRADE_COLORS[g], alpha=0.5, s=25, label=f'Grade {g}', edgecolors='none')
ax.axvline(0.08, color='k', linestyle='--', lw=0.8)
ax.axvline(0.25, color='k', linestyle=':',  lw=0.8)
ax.axhline(8.0,  color='k', linestyle='--', lw=0.8)
ax.axhline(15.0, color='k', linestyle=':',  lw=0.8)
ax.set_xlabel('Displacement', fontweight='bold')
ax.set_ylabel('Angulation (°)', fontweight='bold')
ax.set_title('Displacement vs Angulation', fontweight='bold')
ax.legend(fontsize=9)

ax = fig.add_subplot(gs[1, 2])
cap_lat = lat_df[lat_df['capitellum_confidence'] > 0.3]
for g in [1, 2, 3]:
    sub = cap_lat[cap_lat['grade'] == g]
    ax.scatter(sub['ahl_ratio'], sub['posterior_continuity'],
               c=GRADE_COLORS[g], alpha=0.5, s=25, label=f'Grade {g}', edgecolors='none')
ax.axvline(-0.66, color='k', linestyle='--', lw=0.8)
ax.axhline(0.35,  color='k', linestyle='--', lw=0.8)
ax.set_xlabel('AHL ratio', fontweight='bold')
ax.set_ylabel('Posterior continuity', fontweight='bold')
ax.set_title('AHL vs Posterior  (cap detected)', fontweight='bold')
ax.legend(fontsize=9)

ax = fig.add_subplot(gs[1, 3])
feat_cols = ['displacement', 'angulation_deg', 'ahl_ratio', 'posterior_continuity']
X_lat = lat_df[feat_cols].fillna(0).values
y_lat = lat_df['grade'].values
if len(np.unique(y_lat)) >= 2 and len(X_lat) >= 10:
    lda  = LinearDiscriminantAnalysis(n_components=min(2, len(np.unique(y_lat))-1))
    X_ld = lda.fit_transform(_SS().fit_transform(X_lat), y_lat)
    for g in [1, 2, 3]:
        mask = y_lat == g
        if X_ld.shape[1] >= 2:
            ax.scatter(X_ld[mask, 0], X_ld[mask, 1],
                       c=GRADE_COLORS[g], alpha=0.6, s=25, label=f'G{g}', edgecolors='none')
            ax.set_xlabel('LD1'); ax.set_ylabel('LD2')
        else:
            ax.scatter(X_ld[mask, 0], np.zeros(mask.sum()) + g * 0.05,
                       c=GRADE_COLORS[g], alpha=0.6, s=25, label=f'G{g}', edgecolors='none')
            ax.set_xlabel('LD1')
    ev = lda.explained_variance_ratio_
    ax.set_title(f'LDA projection\n({", ".join(f"{v:.0%}" for v in ev)} variance)', fontweight='bold', fontsize=9)
    ax.legend(fontsize=9)

plt.suptitle('Feature Separability Analysis (lateral view only)', fontsize=13, fontweight='bold')
plt.savefig(OUT_DIR / 'vis12_feature_separability.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## VIS-13. Grade & Confidence Dashboard

# %%
fig, axes = plt.subplots(2, 3, figsize=(17, 9))

# Panel 1: Grade pie
ax = axes[0, 0]
cnt_dict = {g: (grade_rows['grade'] == g).sum() for g in [1, 2, 3]}
no_det = len(df) - len(grade_rows)
vals = [cnt_dict[g] for g in [1, 2, 3]] + [no_det]
colors_pie = [GRADE_COLORS[1], GRADE_COLORS[2], GRADE_COLORS[3], '#aaaaaa']
ax.pie(vals, labels=['Grade I', 'Grade II', 'Grade III', 'No detect'],
       colors=colors_pie, autopct='%1.1f%%', startangle=140,
       textprops={'fontsize': 9})
ax.set_title('Grade Distribution', fontweight='bold')

# Panel 2: Confidence stacked bar per grade
ax = axes[0, 1]
conf_order = ['high', 'medium', 'low', 'borderline']
conf_colors = ['#27ae60', '#f39c12', '#e67e22', '#e74c3c']
bottom_vals = np.zeros(3)
for conf_lvl, c_color in zip(conf_order, conf_colors):
    heights = [
        ((grade_rows['grade'] == g) & (grade_rows['confidence'] == conf_lvl)).sum()
        for g in [1, 2, 3]
    ]
    ax.bar([1, 2, 3], heights, bottom=bottom_vals, color=c_color, label=conf_lvl, edgecolor='black')
    bottom_vals += np.array(heights)
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(['Grade I', 'Grade II', 'Grade III'])
ax.set_ylabel('Count')
ax.set_title('Confidence Level per Grade', fontweight='bold')
ax.legend(loc='upper left', fontsize=8)

# Panel 3: Capitellum detection rate per grade
ax = axes[0, 2]
det_rates = []
for g in [1, 2, 3]:
    sub = grade_rows[grade_rows['grade'] == g]
    if len(sub) == 0:
        det_rates.append(0)
    else:
        det_rates.append((sub['capitellum_confidence'].astype(float) > 0.3).sum() / len(sub) * 100)
bars = ax.bar([1, 2, 3], det_rates, color=[GRADE_COLORS[g] for g in [1, 2, 3]], edgecolor='black')
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(['Grade I', 'Grade II', 'Grade III'])
ax.set_ylabel('Detection rate (%)')
ax.set_ylim(0, 110)
ax.axhline(80, color='gray', linestyle='--', lw=1, label='80% target')
ax.set_title('Capitellum Detection Rate (lateral only)', fontweight='bold')
ax.legend(fontsize=8)
for bar, v in zip(bars, det_rates):
    ax.text(bar.get_x() + bar.get_width()/2, v + 1, f'{v:.0f}%', ha='center', fontsize=9)

# Panel 4: Lateral vs AP per grade
ax = axes[1, 0]
for gi, g in enumerate([1, 2, 3]):
    sub = grade_rows[grade_rows['grade'] == g]
    n_lat = (sub['is_lateral'] == True).sum()
    n_ap  = (sub['is_lateral'] == False).sum()
    ax.bar(gi - 0.2, n_lat, width=0.35, color=GRADE_COLORS[g], label=f'G{g} Lateral' if gi == 0 else '')
    ax.bar(gi + 0.2, n_ap,  width=0.35, color=GRADE_COLORS[g], alpha=0.5,
           label=f'G{g} AP' if gi == 0 else '', hatch='//')
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['Grade I', 'Grade II', 'Grade III'])
ax.set_ylabel('Count')
ax.set_title('Lateral vs AP per Grade', fontweight='bold')
ax.legend(['Lateral (solid)', 'AP (hatched)'], fontsize=8)

# Panel 5: Severity boxplot per grade
ax = axes[1, 1]
sev_data = [grade_rows[grade_rows['grade'] == g]['severity_score'].dropna().values for g in [1, 2, 3]]
bp = ax.boxplot(sev_data, positions=[1, 2, 3], patch_artist=True, widths=0.5)
for patch, g in zip(bp['boxes'], [1, 2, 3]):
    patch.set_facecolor(GRADE_COLORS[g])
    patch.set_alpha(0.7)
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(['Grade I', 'Grade II', 'Grade III'])
ax.set_ylabel('Severity score')
ax.set_title('Severity Score Distribution', fontweight='bold')

# Panel 6: Reliability rate per grade
ax = axes[1, 2]
rel_rates = [(grade_rows[(grade_rows['grade'] == g) & (grade_rows['reliable'] == True)].shape[0]
              / max(1, (grade_rows['grade'] == g).sum()) * 100) for g in [1, 2, 3]]
bars = ax.bar([1, 2, 3], rel_rates, color=[GRADE_COLORS[g] for g in [1, 2, 3]], edgecolor='black')
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(['Grade I', 'Grade II', 'Grade III'])
ax.set_ylabel('Reliable rate (%)')
ax.set_ylim(0, 110)
ax.axhline(90, color='gray', linestyle='--', lw=1, label='90% target')
ax.set_title('Analysis Reliability Rate', fontweight='bold')
ax.legend(fontsize=8)
for bar, v in zip(bars, rel_rates):
    ax.text(bar.get_x() + bar.get_width()/2, v + 1, f'{v:.0f}%', ha='center', fontsize=9)

plt.suptitle('Grade & Confidence Dashboard', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'vis13_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## VIS-14. Borderline / Low-confidence Gallery

# %%
if 'confidence' in grade_rows.columns:
    border_df = grade_rows[grade_rows['confidence'].isin(['borderline', 'low'])].copy()
else:
    border_df = grade_rows.copy()

border_df = border_df.sort_values('grade').reset_index(drop=True)
n_border  = min(16, len(border_df))

if n_border == 0:
    print('Không có ảnh borderline/low confidence.')
else:
    n_cols_b = 4
    n_rows_b = (n_border + n_cols_b - 1) // n_cols_b
    fig, axes = plt.subplots(n_rows_b, n_cols_b, figsize=(5.5 * n_cols_b, 5 * n_rows_b),
                              gridspec_kw={'wspace': 0.05, 'hspace': 0.50})
    axes_flat = axes.flatten() if n_rows_b > 1 else np.array(axes).flatten()

    for idx_b in range(n_border):
        row_data = border_df.iloc[idx_b]
        img_name = row_data['image']
        g        = int(row_data['grade'])

        _, roi_bgr = load_roi(img_name)
        ax = axes_flat[idx_b]
        if roi_bgr is None:
            ax.axis('off'); continue

        debug_vis = analyzer.debug_image(roi_bgr)
        ax.imshow(cv2.cvtColor(debug_vis, cv2.COLOR_BGR2RGB))
        for sp in ax.spines.values():
            sp.set_edgecolor(GRADE_COLORS[g]); sp.set_linewidth(3)

        title_lines = [
            f'Grade {g}  conf={row_data["confidence"]}',
            f'd={float(row_data["displacement"]):.2f}  ang={float(row_data["angulation_deg"]):.1f}°',
            f'ahl={float(row_data["ahl_ratio"]):.2f}  cap={float(row_data["capitellum_confidence"]):.2f}',
            f'post={float(row_data["posterior_continuity"]):.2f}',
        ]
        ax.set_title('\n'.join(title_lines), fontsize=7, color=GRADE_COLORS[g], fontweight='bold')
        ax.axis('off')

    for idx_b in range(n_border, len(axes_flat)):
        axes_flat[idx_b].axis('off')

    plt.suptitle(f'Borderline/Low-confidence Gallery  (n={n_border})', fontsize=13, fontweight='bold')
    plt.savefig(OUT_DIR / 'vis14_borderline_gallery.png', dpi=150, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## VIS-15. Single Image Full Debug Panel (v8)

# %%
IDX_DEBUG = 0   # ← đổi số này để xem ảnh khác

img_path_dbg = test_imgs[IDX_DEBUG]
print(f'Ảnh: {img_path_dbg.name}')
raw_dbg     = np.fromfile(str(img_path_dbg), dtype=np.uint8)
img_bgr_dbg = cv2.imdecode(raw_dbg, cv2.IMREAD_COLOR)
H_d, W_d    = img_bgr_dbg.shape[:2]

det_res_dbg = det_model(img_bgr_dbg, verbose=False, conf=CONF_THR)
boxes_dbg   = det_res_dbg[0].boxes

if len(boxes_dbg) == 0:
    print('Không detect được fracture.')
else:
    best_dbg         = max(boxes_dbg, key=lambda b: float(b.conf[0]))
    x1d, y1d, x2d, y2d = best_dbg.xyxy[0].cpu().numpy().astype(int)
    bw_d, bh_d = (x2d - x1d), (y2d - y1d)
    pxd, pyd  = int(PAD * bw_d), int(PAD * bh_d)
    x1c_d = max(0, x1d-pxd); y1c_d = max(0, y1d-pyd)
    x2c_d = min(W_d, x2d+pxd); y2c_d = min(H_d, y2d+pyd)
    roi_bgr_dbg = img_bgr_dbg[y1c_d:y2c_d, x1c_d:x2c_d]

    yolo_cy_d = (y1d + y2d) / 2.0
    yolo_frac_row_d = int((yolo_cy_d - y1c_d) / max(1, y2c_d - y1c_d) * analyzer.S)

    roi_d  = cv2.resize(roi_bgr_dbg, (analyzer.S, analyzer.S))
    gray_d = cv2.cvtColor(roi_d, cv2.COLOR_BGR2GRAY)
    enh_d  = analyzer.clahe.apply(gray_d)
    b_v7_d = segment_bone_v7(enh_d)
    b_v8_d = analyzer._segment_bone(enh_d)

    lat_d       = analyzer._is_lateral_view(b_v8_d)
    frac_row_d  = int(np.clip(yolo_frac_row_d, analyzer.S * 0.15, analyzer.S * 0.75))
    widths_d    = np.array([(b_v8_d[r] > 0).sum() for r in range(analyzer.S)], dtype=float)
    smooth_d    = uniform_filter1d(widths_d, size=15)

    metrics_d   = analyzer.analyze(roi_bgr_dbg, yolo_frac_row=yolo_frac_row_d)
    result_d    = gartland_grade(metrics_d)
    debug_vis_d = analyzer.debug_image(roi_bgr_dbg, yolo_frac_row=yolo_frac_row_d)

    fig_d = plt.figure(figsize=(24, 18))
    gs_d  = fig_d.add_gridspec(3, 4, hspace=0.40, wspace=0.18)
    view_tag = 'LATERAL' if lat_d else 'AP VIEW'

    # 1. X-ray gốc + YOLO box
    ax = fig_d.add_subplot(gs_d[0, 0])
    vis1 = cv2.cvtColor(img_bgr_dbg.copy(), cv2.COLOR_BGR2RGB)
    cv2.rectangle(vis1, (x1d, y1d), (x2d, y2d),    (220, 50, 50), 3)
    cv2.rectangle(vis1, (x1c_d, y1c_d), (x2c_d, y2c_d), (255, 165, 0), 2)
    ax.imshow(vis1)
    ax.set_title(f'1. X-ray gốc [{view_tag}]\ndet_conf={float(best_dbg.conf[0]):.2f}',
                 fontweight='bold')
    ax.axis('off')

    # 2. ROI resize
    ax = fig_d.add_subplot(gs_d[0, 1])
    ax.imshow(cv2.cvtColor(roi_d, cv2.COLOR_BGR2RGB))
    ax.set_title('2. ROI resize → 512×512', fontweight='bold'); ax.axis('off')

    # 3. CLAHE
    ax = fig_d.add_subplot(gs_d[0, 2])
    ax.imshow(enh_d, cmap='gray')
    ax.set_title('3. CLAHE', fontweight='bold'); ax.axis('off')

    # 4. v7 mask
    ax = fig_d.add_subplot(gs_d[0, 3])
    ax.imshow(mask_overlay(enh_d, b_v7_d, (220, 180, 0)))
    ax.set_title(f'4. v7 Bone mask  [{(b_v7_d>0).sum()/(analyzer.S**2)*100:.1f}%]', fontweight='bold')
    ax.axis('off')

    # 5. v8 mask
    ax = fig_d.add_subplot(gs_d[1, 0])
    ax.imshow(mask_overlay(enh_d, b_v8_d, (50, 230, 80)))
    ax.set_title(f'5. v8 Bone mask  [{(b_v8_d>0).sum()/(analyzer.S**2)*100:.1f}%]', fontweight='bold')
    ax.axis('off')

    # 6. Fracture split
    ax = fig_d.add_subplot(gs_d[1, 1])
    split_vis = cv2.cvtColor(enh_d, cv2.COLOR_GRAY2RGB)
    split_vis[:frac_row_d, :] = (split_vis[:frac_row_d, :] * 0.6 + np.array([0, 80, 150]) * 0.4).astype(np.uint8)
    split_vis[frac_row_d:, :] = (split_vis[frac_row_d:, :] * 0.6 + np.array([200, 120, 0]) * 0.4).astype(np.uint8)
    cv2.line(split_vis, (0, frac_row_d), (analyzer.S, frac_row_d), (0, 255, 255), 3)
    ax.imshow(split_vis)
    ax.set_title(f'6. Fracture split  row={frac_row_d}', fontweight='bold'); ax.axis('off')

    # 7. Width profile
    ax = fig_d.add_subplot(gs_d[1, 2])
    ax.plot(widths_d, np.arange(analyzer.S), 'r-', lw=1, label='raw')
    ax.plot(smooth_d, np.arange(analyzer.S), 'b-', lw=2, label='smooth')
    ax.axhline(frac_row_d, color='cyan', linestyle='--', lw=2, label=f'frac={frac_row_d}')
    ax.axhspan(int(analyzer.S * 0.25), int(analyzer.S * 0.80), alpha=0.07, color='green', label='search zone')
    ax.invert_yaxis()
    ax.set_xlabel('Bone width (px)')
    ax.set_title('7. Width profile', fontweight='bold')
    ax.legend(fontsize=7)

    # 8. RANSAC AHL
    ax = fig_d.add_subplot(gs_d[1, 3])
    if lat_d:
        prox_b_d = b_v8_d[:frac_row_d, :]
        cmp_d = ransac_polyfit_compare(prox_b_d, enh_d, frac_row_d, analyzer.S)
        ahl_vis = cv2.cvtColor(enh_d, cv2.COLOR_GRAY2BGR)
        cv2.line(ahl_vis, (0, frac_row_d), (analyzer.S, frac_row_d), (0, 255, 255), 1)
        for sd in cmp_d.values():
            inl_mask = sd.get('inlier')
            for i, (row_pt, col_pt) in enumerate(sd['pts']):
                is_inlier = bool(inl_mask[i]) if inl_mask is not None and i < len(inl_mask) else True
                color = (0, 220, 0) if is_inlier else (0, 0, 220)
                cv2.circle(ahl_vis, (int(col_pt), int(row_pt)), 2, color, -1)
            if sd['ransac'] is not None:
                x0r = int(np.clip(np.polyval(sd['ransac'], 0),         0, analyzer.S))
                x1r = int(np.clip(np.polyval(sd['ransac'], analyzer.S), 0, analyzer.S))
                cv2.line(ahl_vis, (x0r, 0), (x1r, analyzer.S), (0, 100, 255), 2)
        ax.imshow(cv2.cvtColor(ahl_vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f'8. RANSAC AHL\nratio={result_d["ahl_ratio"]:.3f}  cap_conf={result_d["capitellum_confidence"]:.2f}',
                     fontweight='bold')
    else:
        ax.text(0.5, 0.5, 'AP VIEW\nAHL N/A', ha='center', va='center',
                transform=ax.transAxes, fontsize=14, color='red')
    ax.axis('off')

    # 9. LoG Capitellum
    ax = fig_d.add_subplot(gs_d[2, 0])
    cap_vis = cv2.cvtColor(enh_d, cv2.COLOR_GRAY2BGR)
    if lat_d:
        cap_res = analyzer._detect_capitellum_with_confidence(enh_d[frac_row_d:, :])
        if cap_res is not None:
            cx_r, cy_r, cr_r, cf_r = cap_res
            cv2.circle(cap_vis, (cx_r, cy_r + frac_row_d), cr_r, (0, 215, 255), 2)
            cv2.drawMarker(cap_vis, (cx_r, cy_r + frac_row_d), (0, 215, 255), cv2.MARKER_CROSS, 12, 2)
            ax.set_title(f'9. LoG Capitellum\nconf={cf_r:.2f}  r={cr_r}px', fontweight='bold')
        else:
            ax.set_title('9. LoG Capitellum\nNOT DETECTED', fontweight='bold', color='red')
    ax.imshow(cv2.cvtColor(cap_vis, cv2.COLOR_BGR2RGB))
    ax.axis('off')

    # 10. Canny posterior
    ax = fig_d.add_subplot(gs_d[2, 1])
    if lat_d:
        _, _, p3_dbg, p4_dbg, cont_dbg, gap_dbg = draw_posterior_debug(b_v8_d, enh_d, frac_row_d, analyzer.S)
        ax.imshow(p4_dbg)
        ax.set_title(f'10. Canny Posterior\ncont={cont_dbg:.2f}  gap={gap_dbg}  stored={result_d["posterior_continuity"]:.2f}',
                     fontweight='bold')
    else:
        ax.text(0.5, 0.5, 'AP VIEW', ha='center', va='center', transform=ax.transAxes, fontsize=14, color='red')
    ax.axis('off')

    # 11. Radon
    ax = fig_d.add_subplot(gs_d[2, 2])
    clean_d = analyzer._largest_component(b_v8_d)
    theta_d = np.linspace(0., 180., 36, endpoint=False)
    try:
        sino_d  = radon(clean_d.astype(float), theta=theta_d, circle=False)
        en_d    = sino_d.max(axis=0)
        dom_d   = float(theta_d[np.argmax(en_d)])
        ax.plot(theta_d, en_d, 'b-', lw=2)
        ax.axvline(dom_d, color='red', lw=2, linestyle='--', label=f'{dom_d:.0f}°')
        ax.axvspan(0, 25, alpha=0.12, color='red', label='AP zone (vertical shaft)')
        ax.axvspan(155, 180, alpha=0.12, color='red')
        ax.set_xlabel('Angle (°)')
        ap_pred = (dom_d <= 25.0) or (dom_d >= 155.0)
        ax.set_title(f'11. Radon View\nPeak={dom_d:.0f}° → {"AP" if ap_pred else "Lateral"}  (classified: {view_tag})', fontweight='bold')
        ax.legend(fontsize=7)
    except Exception:
        ax.text(0.5, 0.5, 'Radon N/A', ha='center', va='center', transform=ax.transAxes)
    ax.tick_params(labelsize=7)

    # 12. Final result
    ax = fig_d.add_subplot(gs_d[2, 3])
    ax.imshow(cv2.cvtColor(debug_vis_d, cv2.COLOR_BGR2RGB))
    g_final = result_d['grade']
    ax.set_title(
        f'12. Result\nGrade {g_final}  conf={result_d["confidence"]}\n'
        f'severity={result_d["severity_score"]:.3f}',
        fontweight='bold', color=GRADE_COLORS.get(g_final, 'black') if isinstance(g_final, int) else 'black'
    )
    ax.axis('off')

    fig_d.suptitle(f'Full Debug v8 — {img_path_dbg.name}  [{view_tag}]',
                   fontsize=13, fontweight='bold')
    plt.savefig(OUT_DIR / f'vis15_debug_{IDX_DEBUG}.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f'\n── Kết quả ──')
    for k, v in result_d.items():
        print(f'  {k:28s}: {v}')

# %% [markdown]
# ## VIS-16. Prediction Gallery — Ảnh kèm Grade dự đoán
#
# Hiển thị một số ảnh kèm **Grade dự đoán cuối cùng** (overlay trực tiếp lên ảnh).

# %%
N_PER_GRADE = 4

gallery_rows = []
for g in [1, 2, 3]:
    sub = grade_rows[grade_rows['grade'] == g].copy()
    if len(sub) == 0:
        continue
    conf_rank = {'high': 0, 'medium': 1, 'low': 2, 'borderline': 3}
    sub['_rank'] = sub['confidence'].map(lambda x: conf_rank.get(x, 4))
    sub = sub.sort_values(['_rank', 'severity_score'],
                          ascending=[True, g != 1])
    gallery_rows.extend(sub.head(N_PER_GRADE).to_dict('records'))

n_show = len(gallery_rows)
if n_show == 0:
    print('Không có ảnh nào để hiển thị.')
else:
    n_cols = N_PER_GRADE
    n_rows = (n_show + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.0 * n_cols, 4.5 * n_rows),
                             gridspec_kw={'wspace': 0.05, 'hspace': 0.30})
    axes_flat = np.array(axes).flatten() if n_rows > 1 else np.atleast_1d(axes).flatten()

    for idx, row in enumerate(gallery_rows):
        ax       = axes_flat[idx]
        img_name = row['image']
        g        = int(row['grade'])
        conf     = row['confidence']
        sev      = float(row['severity_score'])
        d_val    = float(row['displacement'])
        ang_val  = float(row['angulation_deg'])

        _, roi_bgr = load_roi(img_name)
        if roi_bgr is None:
            ax.axis('off'); continue

        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(roi_rgb)
        for sp in ax.spines.values():
            sp.set_edgecolor(GRADE_COLORS[g])
            sp.set_linewidth(5)

        title = (f'GRADE {g}  ·  {conf}\n'
                 f'd={d_val:.2f}  ang={ang_val:.1f}°  sev={sev:.2f}\n'
                 f'{img_name[:25]}')
        ax.set_title(title, fontsize=10, color=GRADE_COLORS[g], fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])

    for idx in range(n_show, len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.suptitle('Prediction Gallery — Top samples per Gartland grade',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.savefig(OUT_DIR / 'vis16_prediction_gallery.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Đã hiển thị {n_show} ảnh ({N_PER_GRADE}/grade) trong prediction gallery.')

# %% [markdown]
# ## VIS-17. Đóng gói toàn bộ output thành ZIP

# %%
import shutil
ZIP_BASENAME = 'outputv8'
zip_target   = Path.cwd() / ZIP_BASENAME

zip_path = shutil.make_archive(
    base_name = str(zip_target),
    format    = 'zip',
    root_dir  = str(OUT_DIR.parent),
    base_dir  = OUT_DIR.name,
)
zip_path = Path(zip_path)

size_mb = zip_path.stat().st_size / (1024 * 1024)
print(f'OK: {zip_path}')
print(f'  Size  : {size_mb:.2f} MB')
print(f'  Files : {sum(1 for _ in OUT_DIR.rglob("*") if _.is_file())} files in {OUT_DIR}')
print()
print('-> Trên Kaggle: panel "Output" bên phải, tải file outputv8.zip về.')
