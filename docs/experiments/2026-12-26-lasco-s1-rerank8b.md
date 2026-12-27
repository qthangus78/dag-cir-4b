# 2026-12-26 — S1 và Qwen 8B lọc LaSCo train từ WeMM

Khởi chạy theo yêu cầu của Thắng. [Notebook riêng tư v1](https://www.kaggle.com/code/thngtrnnhquc/cs419-lasco-s1-rerank-8b/versions/1/log) đã chạy xong. Mục tiêu là giữ đủ top 50 cho tối đa 3.000 câu, chỉ chấm sâu sau khi kiểm tra chất lượng ảnh đúng.

- Commit `6c6b052f82cb186440cc681b64c2938c1d8079c6`, cây Git có thay đổi. SHA-256 mã và lệnh chạy `a9a3b7b83d63b7cb9ebcd011f463a6377ae8183eee66f55a4fc6853de8dd406d`. SHA-256 notebook cục bộ `c3dcbc875abd61b0e24c8537f6558f275d3c6435c7515de2911f1202b7dd76b5`. Đã đối chiếu bốn cell mã trên Kaggle.
- [Thiết lập chọn câu và chấm điểm](2026-12-26-wemm-offline.yaml) trong mục `selection` và [batch theo VRAM](../../configs/s1_mining.yaml). Yêu cầu RTX PRO 6000, BF16, Internet tắt. Nếu còn ít nhất 64 GiB sau khi nạp từng model, S1 dùng batch 32, 8B tối đa 64 cặp với 65.536 token sau padding, batch ảnh 16. Có giảm batch khi hết VRAM.
- [Quick Save WeMM](https://www.kaggle.com/code/thngtrnnhquc/cs419-wemm-lasco) có 5.000 câu LaSCo train duy nhất và 30.000 ID ảnh COCO train2014 duy nhất. Đã kiểm tra đủ ảnh tham chiếu và ảnh đúng, không trùng ID COCO với `data/cir/val`. WeMM xếp ảnh đúng hạng 1 cho 125 câu. Hai SHA-256 của danh sách đầu vào nằm trong YAML. Ảnh gốc lấy từ [LaSCo Inputs](https://www.kaggle.com/code/thngtrnnhquc/cs419-lasco-inputs).
- BGE-VL-MLLM-S1 (`455ac20c`) và Qwen3-VL-Reranker-8B (`b212dc8c`) chỉ tạo điểm ngoại tuyến. Cả hai vượt 4B. Cấm fallback, `teacher_only=true`, `valid_for_submission=false`, `train_eligible=false`. Chưa train. Xem [ADR 0015](../decisions/0015-offline-labeling-approval.md). Không dùng PinPoint.

## Lệnh đã chạy

```powershell
python -B kaggle/build_lasco_teacher.py
kaggle kernels push -p outputs/lasco_teacher --accelerator NvidiaRtxPro6000 -t 32400
kaggle kernels status thngtrnnhquc/cs419-lasco-s1-rerank-8b
kaggle kernels output thngtrnnhquc/cs419-lasco-s1-rerank-8b -p artifacts/kaggle/cs419-lasco-s1-rerank-8b -q
```

Lần gửi với `-t 43200` báo lỗi lưu. Đã kiểm tra chưa tạo notebook trước khi gửi lại. Chỉ một phiên v1 được tạo.

## Cách lọc và kiểm tra

S1 tìm top 50 bằng FAISS FlatIP, bỏ ảnh tham chiếu. 8B chấm ảnh đúng trước. Giữ câu có điểm từ 0,08 và chấm 9 ảnh khác đầu tiên theo S1. Bỏ câu có hơn 4 ảnh vượt điểm ảnh đúng. Nếu dư, ưu tiên câu WeMM có `target_rank > 1`, giữ thứ tự Quick Save trong từng nhóm. Nếu thiếu, ghi số thiếu và giữ nguyên ngưỡng.

Mỗi câu được chọn cần thêm 40 cặp và thêm 1 cặp nếu ảnh đúng ngoài top 50. Chấm theo vòng 10 ảnh, ghi lại điểm sau từng vòng. Với 3.950 câu qua ngưỡng đầu và 3.000 câu được chọn, dự kiến 160.550–163.550 cặp. Trần tuyệt đối 173.000 cặp nếu cả 5.000 câu qua ngưỡng đầu. Khoảng 6,5 giờ GPU là ước tính ban đầu. Kiểm thử mô phỏng trên danh sách thật với điểm và thứ hạng S1 giả lập cho 162.051 cặp, không phải điểm model.

## Kết quả

Kaggle báo `COMPLETE`. Trong 5.000 câu, 2.576 qua ngưỡng điểm ảnh đúng và 1.703 qua bước so với 9 ảnh khác. Giữ cả 1.703 câu, gồm 118 câu WeMM xếp ảnh đúng ở hạng 1. Trường `complete=false` trong `run.json` do thiếu 1.297 câu so với mục tiêu 3.000. Giữ nguyên ngưỡng. Không tính mAP hay Recall trên tập chọn dữ liệu train.

Đã tải về `artifacts/kaggle/cs419-lasco-s1-rerank-8b/lasco_teacher/` và kiểm tra khớp cả 6 SHA-256 trong `run.json`. Hai ma trận float32 chuẩn L2 có 4.096 chiều, gồm 30.000 hàng theo `gallery_ids.json` và 5.000 hàng theo `s1_top50.jsonl`. Đã đối chiếu từng dòng với `screening.jsonl`. Trong `teacher_scores.jsonl`, 1.173 câu có 50 điểm và 530 câu có thêm điểm ảnh đúng ngoài top 50, tổng cộng 85.680 điểm. Ảnh đúng đứng đầu danh sách điểm, các ảnh còn lại theo thứ tự S1.

RTX PRO 6000 Blackwell Server Edition, BF16, `fallback_mode=false`. S1 có 7.566.264.320 tham số, VRAM đỉnh 25,33 GiB. 8B có 8.767.123.696 tham số, VRAM đỉnh 22,56 GiB. S1 dùng batch 32 cho ảnh và 16 cho truy vấn. 8B giới hạn 64 cặp mỗi batch ở hai bước lọc, 32 cặp ở các vòng sau. Tổng thời gian đo được 11.587,81 giây, gồm cả nạp model và chuẩn bị dữ liệu.

| Bước | Số cặp 8B | Giây |
| --- | ---: | ---: |
| Index ngoại tuyến, mã hóa ảnh và dựng FAISS | — | 4.718,51 + 0,25 |
| Mã hóa truy vấn | — | 991,76 |
| Tìm top 50 | — | 80,55 |
| Ảnh đúng | 5.000 | 322,89 |
| 9 ảnh so sánh | 23.184 | 1.192,30 |
| Vòng 1 | 17.030 | 1.036,70 |
| Vòng 2 | 17.030 | 830,39 |
| Vòng 3 | 17.030 | 1.042,10 |
| Vòng 4 | 17.030 | 829,81 |
| Vòng 5 | 530 | 31,78 |
| Tổng chấm 8B, gồm cả các câu bị loại | 96.834 | 5.285,98 |
