# 19/12/2026 — LoRA V7 trên Kaggle của Bảo

Kaggle nhận [phiên riêng tư số 7](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora/versions/7/log) lúc 09 giờ 33 phút 58 giây UTC+7. Nhóm lưu Output bằng Quick Save sau khi phiên tương tác bị gián đoạn. Theo yêu cầu của nhóm, Codex đã kiểm tra bản lưu và gửi một notebook riêng để tiếp tục cùng lịch train.

## Thiết lập

- [Kế hoạch V7](../research/2026-12-19-reranker-lora-v7.md) kiểm tra tác động chung của việc tăng tỷ lệ truy vấn nhiều đích và giảm trọng số nhãn chưa xác minh. [YAML V7](../../configs/reranker_lora_v7.yaml) ghi đè [LoRA nền](../../configs/reranker_lora.yaml). Seed 42, Qwen gốc, LoRA hạng 16, AdamW, LR đỉnh 0,00005, warmup 28 bước. Chỉ đánh giá adapter cuối sau 936 bước và 85.513 lượt cặp.
- Commit `c85e9af`, cây Git có thay đổi. SHA-256 mã nhúng `797876849bb1d62eea7713857c2e0f3e2c3a6a9b99d6b5f22137edbba772975d`. SHA-256 [notebook](../../artifacts/kaggle/cir-reranker-lora/run-v7/cir-reranker-lora.ipynb) `0c1b81ee89f745efadc113c3ef6d24fced4582304c847fff2aa51ede48dcc24c`.
- Gói ảnh và model offline như [V6](2026-12-18-reranker-lora-v6.md). Tệp nhãn bổ sung nhúng riêng có SHA-256 `4709d772503e92e937d00aa26e9e680e5c35f336e835faf8768fa845bd4490a7`. Đã xác minh hai hash thứ tự, loại 1.004 âm CIRR, giữ 32 cặp mức 0,2 và kiểm tra 41 ánh xạ MERIT theo pixel. Không dùng PinPoint.
- Yêu cầu một RTX PRO 6000, BF16 native, Internet tắt, tối đa 21.600 giây, dành 20 phút cuối để lưu. Mỗi bước tối đa 16 query, mỗi microbatch tối đa 32 cặp và 16.384 token. Chặn fallback và giữ `valid_for_submission: false` vì dùng nhãn bổ sung theo [ADR 0010](../decisions/0010-offline-label-distillation.md).

## Lệnh đã chạy

```powershell
python -X utf8 -u kaggle/pack_reranker_lora_v7.py
python -X utf8 -m unittest discover -s tests -v
python -X utf8 kaggle/build_reranker_lora_v7.py
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run-v7 --accelerator NvidiaRtxPro6000 --timeout 21600
```

## Kết quả kiểm tra tại máy

[184 unit test đạt](../../artifacts/kaggle/cir-reranker-lora/tests-v7.log). [Kiểm tra CPU](../../artifacts/kaggle/cir-reranker-lora/v7/preflight.json) trên 10.475 truy vấn phân biệt cho prompt dài nhất 891 token, nhóm lớn nhất sau đệm 12.320 token. Đã kiểm tra lưu và nạp lại adapter PEFT và RNG trên CPU, biên dịch mã nhúng và kiểm tra lệnh khởi động. Phát lại thứ hạng V5 qua phần tính điểm V7 cho Overall sau trộn 0,749137 trên CIRR val, khớp báo cáo V5. Không chạy train thử.

## Kết quả GPU

Theo [manifest](../../artifacts/kaggle/cir-reranker-lora/download-v7/output/cir_reranker/run_manifest.json), phiên dùng RTX PRO 6000 Blackwell, BF16, 3.554.374.656 tham số, không fallback. Chi phí tạo gallery proxy và chuẩn bị truy vấn ngoại tuyến là 77,83 giây. Dòng cuối [log train](../../artifacts/kaggle/cir-reranker-lora/download-v7/output/cir_reranker/train.jsonl) ghi bước 425, 38.860 cặp, 0 OOM. Traceback do nhóm cung cấp báo `EROFS` khi ghi shard vision trong thư mục tạm. Chưa xác định lý do hệ thống tệp từ chối ghi.

[Checkpoint cuối](../../artifacts/kaggle/cir-reranker-lora/download-v7/output/cir_reranker/last/state.json) ở bước 400, 36.523 cặp. Đã đối chiếu SHA-256 của thứ tự và toàn bộ tệp trong state, kiểm tra 392 tensor LoRA, hai moment AdamW hữu hạn, bước optimizer và scheduler đều là 400, có đủ RNG. Chưa đánh giá adapter. Bước 401 đến 425 trong log cũ sẽ được chạy lại, không cộng dồn hai lần.

## Khôi phục từ bước 400

Kaggle nhận [V7 Resume phiên 1](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora-v7-resume/versions/1/log) lúc 10 giờ 53 phút 22 giây UTC+7, trạng thái ban đầu `QUEUED`. Đã tải lại và đối chiếu cả sáu cell và nguồn đầu vào. Notebook riêng tư, Internet tắt, yêu cầu một RTX PRO 6000 trong tối đa 21.600 giây. Đây là phiên phục hồi bổ sung do nhóm yêu cầu sau sự cố ghi đĩa. Mốc 936 và toàn bộ cấu hình huấn luyện giữ nguyên.

- Commit `e304544`, cây Git có thay đổi. [Builder](../../kaggle/build_reranker_lora_v7_resume.py) giữ nguyên gói V7 cũ ngoại trừ `lora_vision.py` và `lora_v7_train.py`. SHA-256 gói mới `5c67bebe72e2954a32d97e59b458dc997cc81ac3fc72ae9aa8d8bf8290859319`, notebook `9b5d18b50d60ce302418dcd215d87c574e655ff49bdd26ac9451a958a56b4aa0`.
- Dùng Output của notebook cũ làm input, khóa SHA-256 của `last/state.json` tại `bb79e986028ee42bd560cb9c2d4d857f9299e624c5cb9333a706d2b9d8118aea`. Kiểm tra mã nguồn gốc khi nạp, ghi mã nguồn mới khi lưu. Cache vision chỉ dùng RAM, giới hạn 8 GiB mỗi cache. Giữ `valid_for_submission: false` theo ADR 0010.
- [187 unit test đạt](../../artifacts/kaggle/cir-reranker-lora/tests-v7-resume.log), [demo CPU offline đạt](../../artifacts/kaggle/cir-reranker-lora/demo-v7-resume.log). Đã chạy cell kiểm tra trên Output thật và mô phỏng lệnh khởi động tại máy.

```powershell
kaggle -W kernels output bonguynvnl/cir-reranker-lora -p artifacts/kaggle/cir-reranker-lora/download-v7/output --page-size 100 --file-pattern '^(?!.*previous/.*(?:safetensors|resume.pt)).*' -q
python -X utf8 kaggle/build_reranker_lora_v7_resume.py
kaggle -W kernels push -p artifacts/kaggle/cir-reranker-lora/run-v7-resume --accelerator NvidiaRtxPro6000 --timeout 21600
kaggle -W kernels status bonguynvnl/cir-reranker-lora-v7-resume
```

## Kết quả từ Quick Save của V7 Resume

Bản lưu [Output của Bảo](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora-v7-resume/output) đã hoàn tất train và cả bốn tập đánh giá. [Tổng kết](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/summary.json) và [state](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/final/state.json) xác nhận adapter cuối ở bước 936 với 85.513 lượt cặp, 0 OOM. SHA-256 của adapter `4a9a081a188106c62be09b986b1509162c00fb67ca12b9fac7f4cde0fb1a803f` khớp tệp đã tải trước và checkpoint của hai job PinPoint V7. Pha resume train mất 3.369,77 giây, tổng thời gian 10.746,75 giây. Chỉ một checkpoint được đánh giá.

[Manifest](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/run_manifest.json) xác nhận commit `e304544`, cây Git có thay đổi, nguồn nhúng khớp, RTX PRO 6000 Blackwell Server Edition, BF16, 3.554.374.656 tham số, `fallback_mode: false`, `valid_for_submission: false` theo ADR 0010. Dùng 50 ứng viên mỗi query và trộn điểm với α = 0,8. Đã kiểm SHA-256 của bốn ranking theo tổng kết.

| Tập và độ đo sau trộn | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIRR val (4.181), mAP | 0,592681 | 0,695783 | 0,704617 | 0,707579 | 0,707906 |
| CIRR val (4.181), Recall | 0,592681 | 0,852667 | 0,916766 | 0,960536 | 0,970820 |
| CIRR ngoài nhóm chọn cũ (3.620), mAP | 0,592265 | 0,695064 | 0,704295 | 0,707281 | 0,707628 |
| CIRR ngoài nhóm chọn cũ (3.620), Recall | 0,592265 | 0,851105 | 0,917956 | 0,962155 | 0,973204 |
| MERIT proxy (110), mAP | 0,681818 | 0,672434 | 0,697591 | 0,708569 | 0,710543 |
| MERIT proxy (110), Recall | 0,506753 | 0,786688 | 0,883745 | 0,959610 | 0,979697 |

| Tập | Overall Stage 1 | Overall rerank | Overall sau trộn |
| --- | ---: | ---: | ---: |
| CIRR val (4.181) | 0,653288 | 0,712643 | 0,738139 |
| CIRR ngoài nhóm chọn cũ (3.620) | 0,657751 | 0,710707 | 0,738046 |
| MERIT proxy (110) | 0,658593 | 0,720942 | 0,731719 |
| MERIT nhiều đích (46) | 0,583719 | 0,601113 | 0,629032 |
| MERIT nhiều đích có âm khó (31) | 0,591663 | 0,617743 | 0,631312 |

- **CIRR.** Ghép theo ID và kiểm tra thứ tự 50 ứng viên Stage 1 trùng nhau. V5 đạt 0,749137 trên đủ 4.181 câu và 0,749092 trên 3.620 câu ngoài tập chọn cũ. Trên đúng 508 câu ngoài tập chọn mà V6 đã chấm, V5 đạt 0,804227, V6 đạt 0,808820 và V7 đạt 0,787354. Điểm mẫu 508 chỉ mô tả mẫu đó. [Báo cáo CIRR V7](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/eval/final.json)
- **MERIT.** Cùng 110 query và cùng thứ tự 50 ứng viên Stage 1 với [V5 bước 1.953](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/eval/block_1953.json). Overall sau trộn tăng từ 0,706628 lên 0,731719, mAP@10 tăng từ 0,669124 lên 0,697591. Trên nhóm 46 câu nhiều đích, mAP@10 của rerank riêng giảm từ 0,561499 xuống 0,550811, sau trộn đạt 0,588381. Đây là đánh giá trên gallery proxy. [Báo cáo MERIT V7](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/eval/MERIT.json)
- **Tập phụ.** Overall sau trộn đạt 0,846392 trên 120 câu FashionIQ và 0,859815 trên 30 câu M-FashionIQ. [FashionIQ](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/eval/FashionIQ.json), [M-FashionIQ](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/eval/M-FashionIQ.json)

| Độ trễ và bộ nhớ khi rerank + trộn theo batch 4 | CIRR val | MERIT |
| --- | ---: | ---: |
| Tổng thời gian (giây) | 6.761,49 | 315,14 |
| Trung bình (ms/query) | 1.617,15 | 2.864,78 |
| P95 (ms/query) | 1.920,99 | 3.048,69 |
| RAM đỉnh (MiB) | 4.742,27 | 4.735,78 |
| VRAM đỉnh (MiB) | 9.574,11 | 9.733,57 |

Chi phí offline của gallery proxy 2.744 ảnh là 54,03 giây lập index trong tổng 70,25 giây chuẩn bị. CIRR dùng lại Stage 1. [Metadata gallery](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/eval/galleries.json)
