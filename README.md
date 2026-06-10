# AI Model for Pediatric Elbow Fracture Detection on X-ray Images

> **Xây dựng mô hình AI dự đoán gãy xương khuỷu tay ở trẻ em bằng ảnh X-quang**
>
> Đồ án 2 — Trường Đại học Bách Khoa TP.HCM
> Bùi Quốc Triệu — 2213616

Hệ thống hỗ trợ chẩn đoán (CAD) phát hiện và phân loại **gãy trên lồi cầu xương
cánh tay ở trẻ em** (pediatric supracondylar humerus fracture) theo thang
**Gartland I / II / III**, kết hợp **YOLO detection** với **geometric image
analysis** có khả năng giải thích (explainable).

---

## 🔬 Tổng quan phương pháp

```
Ảnh X-quang khuỷu tay
        │
        ▼
  [YOLO detection]  ──→  ROI khớp khuỷu (crop + pad)
        │
        ▼
  [Geometric pipeline]
   ├─ CLAHE + Multi-Otsu / Adaptive  → bone mask
   ├─ Canonical rotation (RANSAC)    → chuẩn hoá trục xương
   ├─ Fracture row detection         → vị trí gãy
   ├─ AHL (Anterior Humeral Line)    → đường lồi cầu trước
   ├─ Capitellum detection (LoG)     → chỏm con + confidence
   ├─ Posterior cortex continuity    → vỏ xương sau
   └─ Angulation / Displacement      → góc & độ di lệch
        │
        ▼
  [3-rule clinical grading]  (Skaggs & Flynn 2010)
        │
        ▼
  Gartland Grade I / II / III  + confidence
```

---

## 📁 Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `yolo_GARLAND/gartland_geometric_v8.py` | Pipeline v8 — bản nâng cấp toàn diện (8 thuật toán mới) |
| `yolo_GARLAND/gartland_geometric_v8.ipynb` | Notebook v8 (sinh từ `.py`) |
| `yolo_garland_v5/yolo-gartlan-v5.ipynb` | Pipeline v5 — voting-based grading |
| `yolo_garland_v4/yolo-gartland.ipynb` | Pipeline v4 — baseline cổ điển |
| `train_yolo/` | Notebook & screenshot huấn luyện YOLO trên PediaSHF |

---

## ⚙️ Các phiên bản pipeline

| Phiên bản | Đặc điểm chính |
|---|---|
| **v4** | Baseline — Otsu đơn ngưỡng, Polyfit OLS, HoughCircles, voting 4 tín hiệu |
| **v5** | + Radon view classifier (AP/Lateral), capitellum confidence, ROI viewer 12 panel |
| **v8** | + Multi-Otsu, RANSAC canonical rotation, LoG capitellum, Auto-Canny posterior, **3-rule grading lâm sàng** |

> Chi tiết 32 lỗi đã sửa qua các phiên bản được trình bày trong luận văn.

---

## 🚀 Chạy thử

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install ultralytics opencv-python scikit-image scikit-learn matplotlib pandas

# Tải model weights (KHÔNG kèm trong repo — xem mục Models) rồi mở notebook
jupyter notebook yolo_GARLAND/gartland_geometric_v8.ipynb
```

---

## 📦 Models & Datasets (không kèm trong repo)

Bị loại trừ khỏi git do dung lượng / bản quyền — tải riêng:

| File | Mô tả |
|---|---|
| `best.pt` (≈49 MB) | YOLO detector huấn luyện trên PediaSHF |
| **PediaSHF** dataset | Ảnh X-quang khuỷu nhi + nhãn bbox |
| **MURA-v1.1** | Dataset musculoskeletal (Stanford) |

> Liên hệ tác giả hoặc dùng GitHub Releases để lấy model weights.

---

## ⚠️ Giới hạn

- **Chưa có ground-truth nhãn Gartland** — pipeline được kiểm chứng định tính
  trên ảnh PediaSHF, chưa đo accuracy định lượng so với chẩn đoán bác sĩ.
- Các phép đo từ xử lý ảnh ≠ phép đo giải phẫu thật (sai số 10–30%).
- Hệ thống mang tính **hỗ trợ**, không thay thế chẩn đoán lâm sàng.

---

## 📚 Tài liệu tham khảo chính

- Gartland JJ. *Management of supracondylar fractures of the humerus in children.* 1959.
- Skaggs DL, Flynn JM. *Supracondylar fractures of the distal humerus.* 2010.
- Yosinski et al. *How transferable are features in deep neural networks?* NeurIPS 2014.

---

*Tác giả: Bùi Quốc Triệu (2213616) — Đại học Bách Khoa TP.HCM*
