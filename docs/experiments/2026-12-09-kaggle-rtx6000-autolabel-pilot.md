# 2026-12-09 — Pilot auto-label 64 query trên Kaggle RTX PRO 6000

- **Người chạy:** Bảo; Codex phân tích log do Bảo cung cấp tại `temp.log`.
- **Câu hỏi:** Bộ chạy đã hết chờ metadata và hoàn tất chưa? Mức dùng khoảng 9/96 GB VRAM có chỉ ra vấn đề hiệu năng không?
- **Commit/source:** TODO: lấy `candidates_meta.json`/`score_profile.json` của run. Log chỉ cho thấy overlay `autolabel_code_patch_2bd653dfc59a`; không đủ xác nhận hash source, commit hoặc trạng thái Git của source đã upload.
- **Config:** Notebook diagnostic, 64 query CIRR train, full gallery 16.939 ảnh. TODO: lấy `run_config.yaml` để xác nhận batch/dtype/resolution thực tế. Notebook được bàn giao mặc định reranker batch 16, auto dtype, K truy hồi 20, max_pixels 262144; không xem mặc định này là cấu hình đã được log xác nhận.
- **Dữ liệu:** CIRR train, 28.225 annotation được đọc để tạo nhóm; chọn 64 query. Không có bằng chứng dùng PinPoint trong run.
- **Phần cứng/môi trường từ preflight:** NVIDIA RTX PRO 6000 Blackwell Server Edition, 94,9705 GiB, CUDA capability 12.0, bf16 có hỗ trợ, kernel CUDA PASS. Python 3.13.16, torch `2.11.0+cu130`, torchvision `0.26.0+cu130`, transformers `5.20.2`, qwen-vl-utils `0.0.14`, numpy `2.1.3`, Pillow `13.0.0`, PyYAML `6.0.3`, safetensors `0.8.0`, huggingface-hub `1.33.0`.
- **Model:** BGE và Qwen local trong Dataset runtime. TODO: audit/hash weights từ artifact; preflight để `revision: null` khi dùng local paths.
- **Chế độ:** report `fallback_mode: false`, `valid_for_submission: false`; đây là dữ liệu chuẩn bị train, không phải ZIP nộp, không có mAP/Recall hay bằng chứng student tốt hơn.

## Bằng chứng và trạng thái hoàn tất

`temp.log` SHA256: `c4620231792a86177bc78aaae112dff8b8daff16a785438b5b01dae1867721f8`. Giữ nguyên log người dùng. Tóm tắt máy đọc ở `outputs/kaggle_rtx6000_pilot_log_summary.json`.

- Mine đọc và encode đủ **16.939 ảnh**, tạo candidate cho **64/64 query**.
- Score in đủ 64 bản ghi tiến độ, dòng cuối **25,68 cặp/giây**. Đây là tốc độ tích lũy ở pha chấm, không phải tốc độ end-to-end.
- Export hoàn tất và in quality report. Report in hai lần vì CLI và cell notebook cùng in; không phải hai lượt chạy độc lập.
- Không có traceback exception. Stack dump ở mốc 90 giây là faulthandler chẩn đoán; parent đang `subprocess.wait` trong lúc child tiếp tục chấm và hoàn tất.
- Heartbeat cuối ở 136,7 giây khi đã vào export; không có timestamp hoàn tất nên không báo thời gian tổng chính xác.

| Mục | Kết quả trong log |
| --- | ---: |
| Query chọn | 64 |
| Partition train / calibration / audit | 48 / 9 / 7 |
| Teacher throughput cuối pha score | 25,68 cặp/giây |
| Positive / negative calibration | 9 / 36 |
| Positive threshold / negative threshold | Chưa có / chưa có |
| Cặp train giữ nhãn positive / negative gốc | 48 / 192 |
| Cặp train unjudged giữ unknown | 792 |
| Cặp có candidate reserved bị loại | 103 |
| VRAM người chạy quan sát | khoảng 9 GB trong UI; chưa có peak allocator chính xác |

Thiếu 30 positive calibration tối thiểu nên `insufficient_calibration` là hành vi đúng. Chưa sinh pseudo-positive/pseudo-negative mới; chưa được coi là đã xác nhận chất lượng teacher trên gallery unjudged.

Candidates SHA256 `374d834c664b17856fac59ff5ee94eb523be357b49f59e3205895b1742329dcc`.
Scores SHA256 `5c7ff0828cf77592efe09351207085b6c7cf2c3657636de9a6ba9bc35a97b460`.
Labels SHA256 `b5d655b0bdd1cc2517feda9bb0396ff3f952b782352a07777dede5422db63c41`.

## Nhận xét về VRAM và hiệu năng

Pipeline hiện nạp BGE và Qwen ở các tiến trình/pha khác nhau. Qwen khoảng 2,13B và inference bf16 không cần bộ nhớ optimizer/gradient như train. Mức VRAM thấp hơn 96 GB không tự chứng minh GPU compute chưa bão hòa. Log không có GPU utilization timeline hoặc CUDA-event timing để kết luận nút thắt cuối cùng là CPU, I/O hay GPU.

Score gọi teacher theo từng query; mỗi query lấy top-20 cộng nhãn nhóm bắt buộc rồi khử trùng. Thường khoảng 20–25 candidate. Đặt batch 64/128 không tự gom nhiều query, nên không tạo forward batch cỡ đó trong đường gọi hiện tại. Batch 32 có thể gộp một query vào một forward thay vì hai khi batch 16, nhưng lợi ích cần đo.

Pillow có một `DecompressionBombWarning` cho ảnh 92.150.000 pixel khi encode gallery; run vẫn hoàn tất. Đây là dấu hiệu cần xét chi phí decode, không phải chứng cứ notebook treo hoặc lý do tắt bảo vệ ảnh. Không thay ảnh hay tăng pixel budget trong lượt phân tích này.

## Bước tiếp theo

1. Lưu toàn bộ output Kaggle, nhất là run_config, audits, score_profile và metadata.
2. Thử batch 32 trên 512 query CIRR train, output mới. Nếu cần so tốc độ, dùng cùng query selection và cấu hình ngoài batch; lưu ý cache khác config phải ở output riêng.
3. Kiểm throughput, peak VRAM thực đo và chất lượng ngưỡng/audit; 512 query làm tăng mẫu calibration nhưng không bảo đảm threshold đạt target precision.
4. Muốn batch thật 64–128 cần thêm batching nhiều query, giữ thứ tự cặp/hash/resume và so kết quả trước khi dùng. Đây chưa được triển khai trong lượt này.

Ước tính duy nhất: 28.225 query × 20–25 cặp / 25,68 cặp/giây tương ứng khoảng **6,11–7,63 giờ** cho score nếu throughput và số cặp tương tự pilot. Không bao gồm mọi chi phí indexing, hashing, startup, export và biến động hệ thống; không coi là thời gian chạy đã đo.
