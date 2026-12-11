# CIR & PinPoint Visual Analytics Studio (`cir_pinpoint_viz`)

Web workbench độc lập, **chỉ đọc (read-only)** dùng để trực quan hóa dữ liệu, phân tích lỗi và đối chiếu nhiều lần chạy trên **CIRR**, **PinPoint**, **Demo**, hoặc các dataset/kết quả mở rộng trong tương lai.

Thư mục này hoàn toàn tách biệt: **không sửa bất kỳ code hay file nào ở bên ngoài `cir_pinpoint_viz/`**.

## Chạy Web Studio (PowerShell)

```powershell
.\.venv\Scripts\uvicorn.exe cir_pinpoint_viz.server:app --host 127.0.0.1 --port 8010
```

Hoặc:

```powershell
.\.venv\Scripts\python.exe -m cir_pinpoint_viz.server
```

Sau đó mở trình duyệt tại `http://127.0.0.1:8010`.

## Tính năng chính

1. **Hỗ trợ đa dataset tự động (Read-Only):**
   - **PinPoint (`data/pinpoint-dataset/`):** Đọc trực tiếp `pinpoint_licensed.parquet` (7.635 queries, 23 categories, `l1_interest`, `skin_tone_bucket`, câu hỏi/phủ định/đa ảnh) và hiển thị 109.598 ảnh cục bộ trong `images/`. Không ghi file đánh dấu hay làm thay đổi trạng thái thư mục dữ liệu.
   - **CIRR (`val`, `test1`, `train`):** Đọc `target_hard`, `target_soft >= 0.5`, và `img_set` hard negatives.
   - **Demo & Custom datasets:** Có thể đăng ký thêm tập dev mới (ví dụ CIRCO val, FashionIQ val) vào `cir_pinpoint_viz/custom_registry.json`.
2. **Tự động nhận diện mọi định dạng kết quả:**
   - 11 file baseline chính thức trong `data/pinpoint-dataset/standardized_results/*.json`.
   - File `.zip` từ Kaggle (`kaggle_results/*.zip`), gồm cả `*.result.json`, `*.retrieval.json`, và các arm trong `results/replays/*.json`.
   - Thư mục trong `outputs/` (`results.jsonl`, `results.json`, `pipeline_diagnostics.json`, `work/stage1.jsonl`, `work/rerank_scores*.jsonl`).
   - Upload hoặc đăng ký nóng file `.json`, `.jsonl`, `submission.csv`, `.zip` ngay trên giao diện web (lưu cục bộ trong `cir_pinpoint_viz/uploads/`).
3. **Overview & Slice Breakdown:**
   - Tính lại toàn bộ metric chuẩn CS419 & PinPoint (`Overall_Score`, `mAP@K`, `Recall@K`, `NegRecall@10`, `Delta_mAP%`, `Ling_Sens`).
   - Phân rã theo từng lát cắt: **23 Category**, **Monk Skin Tone (Fairness)**, **1-ảnh vs 2-ảnh**, **Câu hỏi vs Mệnh lệnh**, **Độ dài câu**, **Cờ phủ định**. Click vào bất kỳ dòng nào để lọc ngay các truy vấn tương ứng.
4. **Query Inspector & Stage Trace:**
   - Hiển thị 1..N ảnh tham chiếu, nhãn đúng, hard negative, soft target và Top-50 dự đoán.
   - Khi có trace 2 pha: hiển thị rank Stage-1, mũi tên dịch chuyển thứ hạng (`↑`/`↓`), biểu đồ phân tán `Stage-1 Score vs P(yes)`, và **What-If Fusion Simulator** (chỉ bật cho CIRR/dev; khóa cứng trên PinPoint theo `DR-02`).
   - Phím tắt: `J` / `K` chuyển truy vấn, `/` tìm kiếm, `Esc` đóng lightbox.
5. **Compare Runs (A vs B) & Paraphrase Lab & Export Báo cáo:**
   - So sánh đối đầu 2 lần chạy (Win/Loss/Tie, độ bổ sung pool@50, Top Wins/Regressions kèm filmstrip Top-20 song song).
   - Gom cụm 6 paraphrase của PinPoint để đo độ biến động `Ling. Sens.`.
   - Xuất trực tiếp báo cáo Markdown (`.md`) phục vụ phần phân tích lỗi (`RR-02`) trong báo cáo cuối kỳ.

## Chạy Unit Test riêng cho Studio

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s cir_pinpoint_viz\tests -v
```
