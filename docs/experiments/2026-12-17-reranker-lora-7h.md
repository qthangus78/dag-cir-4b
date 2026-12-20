# 17/12/2026 — LoRA reranker Shared Qwen trên tài khoản Kaggle của Bảo

- **Người chạy** Codex theo yêu cầu của nhóm, notebook riêng tư `bonguynvnl`.
- **Câu hỏi** Sau một lượt qua 31.245 câu có nhãn, điểm trộn trên CIRR val thay đổi thế nào so với [Shared Qwen gốc](2026-12-12-cirr-shared-qwen-full-benchmark.md)?
- **Commit** `c85e9af`, cây mã có thay đổi. SHA-256 mã nhúng `b9df7e8f728b9914ab2bc3df2c2eaf4825618c21f6e1019948ee75725e623fe7`. Đối chiếu với `run_manifest.json` khi đọc kết quả.
- **Cấu hình** [LoRA](../../configs/reranker_lora.yaml), [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), [ADR 0013](../decisions/0013-reranker-lora.md). Hạng 16, alpha 32, dropout 0,05, AdamW, LR đỉnh 0,00005, warmup 59 bước, BF16, LoRA và BCE FP32. Mỗi bước 16 lượt, giữ nhóm cuối 15 lượt ở mỗi mốc.
- **Dữ liệu** File truy vấn train có SHA-256 `da6c26333869b5f851e9ceb67a44a205eeb4aa7f685c168465605d14ba2a7730`. Gói 3.755.643.059 byte, SHA-256 `24f961995b01b41152aa00d191cd1bf27c7355596f8c958f3eea347d0cc784da`, đã kiểm tra giải mã cả 35.615 ảnh. Có cảnh báo ảnh 92.150.000 pixel.
- **Phần cứng** Chuẩn bị trên CPU Kaggle, yêu cầu đúng một RTX PRO 6000 có BF16 native cho phiên chính.
- **Xuất kết quả** Chế độ nghiêm ngặt. Giữ `valid_for_submission: false` vì đây là nghiên cứu dùng nhãn bổ sung theo [ADR 0010](../decisions/0010-offline-label-distillation.md). Không dùng PinPoint.
- **Phạm vi** 561 query tune nằm trong 4.181 query CIRR val. 260 query ngoài chấm trên gallery proxy 2.744 ảnh, báo riêng. M-FashionIQ và FashionIQ có cặp ảnh chung.

## Lệnh đã chạy

```powershell
python kaggle/build_reranker_lora.py --inputs-only
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/inputs --timeout 5400
python -X utf8 -u kaggle/pack_reranker_lora.py
Push-Location artifacts/kaggle/cir-reranker-lora
kaggle datasets create -p data -t -q
Pop-Location
python kaggle/build_reranker_lora.py
# Sau khi nối lại phiên tải và xác nhận dataset ready
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run --accelerator NvidiaRtxPro6000 --timeout 25200
# V2 ghi rõ thiết bị, bỏ ghim Docker image và dựng lại notebook
python -X utf8 kaggle/build_reranker_lora.py
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run --accelerator NvidiaRtxPro6000 --timeout 25080
# V3 giữ nguyên notebook, đổi metadata trong thư mục riêng theo mô tả bên dưới
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run-gga --accelerator NvidiaRtxPro6000 --timeout 25080
```

## Kết quả chuẩn bị

[CPU v1](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora-inputs/versions/1/log) báo COMPLETE. Đã kiểm import ngoại tuyến với Python 3.13.18, torch 2.11.0+cpu, Transformers 5.24.1 và PEFT 0.22.0. Manifest `offline.json` có SHA-256 `8f1be64b3b8b9578a74a920566bc2702817885645731e4a8f86f076912f5aaf6`. Kiểm kê kiến trúc bằng PyTorch meta cho 17.432.576 tham số adapter và 3.554.374.656 toàn bộ. Cần kiểm lại trên mô hình thực khi chạy GPU.

Đã xác minh 45.000 dòng lấy mẫu trước khi giữ lần xuất hiện đầu tiên của mỗi câu rồi trộn với seed 42. Cấu hình gốc 15.000/14.380 chỉ dùng để kiểm các file đầu vào. Khi train, hệ số vế âm đổi thành 31.245/30.625. Số dưới đây là số đếm của lịch đã chuẩn bị.

| Mốc | Lượt | Có âm | Cặp | Bước tích lũy |
| --- | ---: | ---: | ---: | ---: |
| 1 | 10.415 | 10.201 | 51.506 | 651 |
| 2 | 10.415 | 10.211 | 51.624 | 1.302 |
| 3 | 10.415 | 10.213 | 51.616 | 1.953 |

## Nhận xét và bước tiếp theo

166 unit test và `python scripts/run_demo_check.py` đã đạt. Trên RTX 4050 cục bộ, thử Qwen thu nhỏ với trọng số ngẫu nhiên, tokenizer thật và ảnh màu tổng hợp cho logit khớp giữa đường cache và đường chuẩn với một và hai ảnh tham chiếu. Đã khôi phục trạng thái sau một lần cập nhật giả lập. Bước này không sử dụng dữ liệu huấn luyện.

Phiên tải ban đầu gián đoạn. Kaggle CLI tiếp tục từ byte 2.560.098.304, tải xong và báo [dataset riêng tư](https://www.kaggle.com/datasets/bonguynvnl/cir-reranker-lora-data) sẵn sàng lúc 20:40 UTC+7. Đã đối chiếu kích thước tệp phía máy chủ. [Nhật ký khởi chạy](../../artifacts/kaggle/cir-reranker-lora/launch.log).

[GPU v1](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora/versions/1/log) dừng ở kiểm tra số GPU và phiên bản Python. [GPU v2](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora/versions/2/log) dùng môi trường Kaggle mặc định và ghi nhận 2 Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130. Cả hai yêu cầu một RTX PRO 6000 và dừng trước khi nạp mô hình. Tổng cộng 0 bước cập nhật. Chưa có adapter hoặc metric.

Nhóm quyết định giữ yêu cầu một RTX PRO 6000 có BF16 native. Không chuyển sang T4 hoặc FP16. Giữ dataset hiện tại và output CPU v1.

[GPU v3](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora/versions/3/log) được gửi lúc 20:51 UTC+7 sau khi người dùng xác nhận có quyền dùng GPU cho dự án. Bản riêng tư trong `run-gga` giữ nguyên notebook v2, thêm `competition_sources: ["generalist-gaming-agent"]` vào metadata. Mã train chỉ dùng dữ liệu CIR đã chuẩn bị, không dùng dữ liệu trò chơi hay nộp bài thi. SHA-256 notebook `d02e684680267bc66d752b475974ea9c625165cde6fa44c00f48b7353eb05e13`. Thời hạn phiên 25.080 giây. Kaggle báo `QUEUED` lúc 20:52 UTC+7.

## Kết quả GPU v3 kiểm tra ngày 18/12

Kaggle trả `ERROR`, trường `failureMessage` rỗng và log phiên là `[]`. [Log train](../../artifacts/kaggle/cir-reranker-lora/download-v3/output/cir_reranker/train.jsonl) ghi đến bước 1.050/1.953 (53,76%), 83.125/154.746 cặp, thời gian từ đầu phiên 4.625,52 giây. Ở mốc cuối, loss dương 0,1440, loss âm 0,1850, LR 2,32 × 10⁻⁵ và tốc độ 21,79 cặp/giây. Bộ đếm OOM bằng 0. TODO xác minh nguyên nhân lỗi nếu Kaggle cung cấp thêm log. Chưa có `best`, `summary.json` hoặc đánh giá đủ 4.181 truy vấn.

```powershell
kaggle kernels status bonguynvnl/cir-reranker-lora
kaggle kernels pull bonguynvnl/cir-reranker-lora -p artifacts/kaggle/cir-reranker-lora/download-v3/notebook -m
kaggle kernels output bonguynvnl/cir-reranker-lora/3 -p artifacts/kaggle/cir-reranker-lora/download-v3/output --page-size 200 -q
```

Đã tải 21 tệp đầu ra. Nội dung các cell khớp bản gửi trong `run-gga`. [Manifest](../../artifacts/kaggle/cir-reranker-lora/download-v3/output/cir_reranker/run_manifest.json) khớp ba SHA-256 của mã, dữ liệu và gói offline. PyTorch đo 3.554.374.656 tham số, gồm 17.432.576 tham số LoRA. Một RTX PRO 6000 Blackwell Server Edition 94,97 GiB, BF16 native, PyTorch 2.11.0+cu130. `fallback_mode: false`, `valid_for_submission: false`.

Đã kiểm SHA-256 theo từng `state.json`, kiểm tra giá trị hữu hạn của cả ba adapter và CRC của hai tệp `resume.pt`. Thư mục `last` có trạng thái để tiếp tục từ bước 1.000 (79.167 cặp), `previous` ở bước 800. Chỉ `block_651` có kết quả đánh giá. Chưa thử chạy tiếp.

### Đối chiếu trên 561 truy vấn tune CIRR val

Đã tính lại bằng `evaluate_predictions` trên nhãn CIRR val cục bộ. Cả 561 danh sách 50 ứng viên Stage 1 trùng nhau cả về ID lẫn thứ tự với [benchmark ngày 12/12](2026-12-12-cirr-shared-qwen-full-benchmark.md). Các điểm tính lại khớp [đánh giá trên Kaggle](../../artifacts/kaggle/cir-reranker-lora/download-v3/output/cir_reranker/eval/block_651.json). [Điểm và thứ hạng từng truy vấn](../../artifacts/kaggle/cir-reranker-lora/download-v3/verified-cirr-561.json).

| Phương pháp | R@1 | mAP@10 | R@10 | Overall |
| --- | ---: | ---: | ---: | ---: |
| Stage 1 | 45,81% | 57,87% | 84,67% | 62,44% |
| Reranker gốc | 48,13% | 61,02% | 85,74% | 65,15% |
| Reranker LoRA | 57,93% | 68,92% | 90,37% | 72,43% |
| Trộn điểm gốc | 51,87% | 63,88% | 86,27% | 67,63% |
| Trộn điểm LoRA bước 651 | 60,43% | 71,10% | 90,91% | 74,34% |

| Trộn điểm LoRA | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 60,43% | 70,49% | 71,10% | 71,38% | 71,40% |
| Recall | 60,43% | 86,45% | 90,91% | 95,01% | 95,54% |

So với trộn điểm gốc, 72 truy vấn mới đúng ở hạng 1 và 24 truy vấn mất hạng 1. Ảnh đích của truy vấn `35428` lên từ hạng 39 tới 5, còn `29291` tụt từ hạng 4 xuống 26. NegRecall@10 giảm từ 27,56% xuống 17,04%. Tập này dùng để chọn checkpoint nên chưa thể suy rộng mức tăng cho toàn bộ val.

### Kết quả riêng trên gallery proxy

| Nguồn | Truy vấn | mAP@10 sau trộn | R@10 sau trộn | Overall |
| --- | ---: | ---: | ---: | ---: |
| MERIT | 110 | 64,59% | 84,42% | 68,51% |
| FashionIQ | 120 | 78,40% | 95,00% | 81,14% |
| M-FashionIQ | 30 | 78,37% | 100,00% | 82,06% |

### Thời gian và bộ nhớ

- Index offline cho 2.744 ảnh proxy mất 54,23 giây trong 70,24 giây chuẩn bị đánh giá. CIRR dùng lại danh sách Stage 1.
- Log train ghi nhận VRAM dự trữ tối đa 77,53 GiB, RSS cao nhất trong các mẫu 23,84 GiB. Tại bước 1.050, cache trúng 79,53% và thời gian xử lý thị giác tích lũy 428,08 giây. Thiếu số đo riêng cho tổng thời gian cập nhật optimizer do phiên dừng sớm.
- Đánh giá bước 651 đủ 821 truy vấn trong 604,79 giây. Rerank và trộn 50 ứng viên theo batch 4, thời gian phân bổ trung bình 736,61 ms/truy vấn, P95 1.206,99 ms. Profiler ghi RAM đỉnh 24.193,19 MiB và VRAM đỉnh 8.692,90 MiB trong pha này.

## Chạy tiếp trên Kaggle ngày 18/12/2026

Codex gửi [GPU v5](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora/versions/5/log) lúc 06:48 UTC+7 theo yêu cầu của nhóm. Notebook riêng tư, Internet tắt, giữ cấu hình GPU và nguồn đầu vào của v3, bổ sung [checkpoint riêng tư](https://www.kaggle.com/datasets/bonguynvnl/cir-lora-resume-1000). Cây mã tại `c85e9af` có thay đổi. SHA-256 của notebook gửi đi là `6eb2dad60e429865cf1e3613a71a21fd62723fcf70e51b2ef6941babe8b8011f`. Đã tải lại và đối chiếu các cell mã. Mã train nhúng, dữ liệu, lịch lấy mẫu, tham số và giới hạn thời gian giữ nguyên như v3.

Gói `cir_lora_resume_1000.bin` có 287.400.548 byte, SHA-256 `826531a0c11a1aa48cc1ee872c40c13331e487055344c599fdfd0ace2d960ead`. Gói chứa adapter, AdamW, lịch học và trạng thái ngẫu nhiên tại bước 1.000 cùng checkpoint và đánh giá bước 651. Các bước 1.001–1.050 phải chạy lại vì chưa có checkpoint mới hơn. Bản khôi phục bổ sung `steps.jsonl`, `worker.log`, `process.json` và ghi `traceback.txt` khi bắt được ngoại lệ Python trong hàm train.

```powershell
Push-Location artifacts/kaggle/cir-reranker-lora/recovery-v3
kaggle datasets create -p data -t -q
Pop-Location
kaggle datasets status bonguynvnl/cir-lora-resume-1000
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/recovery-v3/run --accelerator NvidiaRtxPro6000 --timeout 25080
kaggle kernels status bonguynvnl/cir-reranker-lora
```

[Log khởi động v5](../../artifacts/kaggle/cir-reranker-lora/recovery-v3/live-v5.log) xác nhận một RTX PRO 6000 Blackwell Server Edition, BF16 native, Python 3.13.16 và PyTorch 2.11.0+cu130. Notebook đã kiểm tra dữ liệu, trọng số, mã nhúng và gói khôi phục. Sau 139,49 giây, optimizer hoàn tất bước 1.001/1.953, tổng cộng 79.246 cặp tính cả phiên trước. Kaggle báo `RUNNING` lúc 06:50 UTC+7.

### Kết quả GPU v5

Kaggle báo `COMPLETE`, tiến trình trả mã 0. [Tổng kết](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/summary.json) xác nhận hoàn tất 1.953 bước và 154.746 cặp, không ghi nhận OOM. [Manifest](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/run_manifest.json) xác nhận tiếp tục từ bước 1.000, cấu hình và dữ liệu khớp v3. Mô hình có 3.554.374.656 tham số, trong đó 17.432.576 tham số LoRA. `fallback_mode: false`, `valid_for_submission: false` do dùng nhãn bổ sung theo ADR 0010.

```powershell
kaggle kernels status bonguynvnl/cir-reranker-lora
kaggle kernels pull bonguynvnl/cir-reranker-lora -p artifacts/kaggle/cir-reranker-lora/download-v5/notebook -m
kaggle kernels output bonguynvnl/cir-reranker-lora -p artifacts/kaggle/cir-reranker-lora/download-v5/output --page-size 200 -q
```

Đã đối chiếu các cell notebook với bản gửi và tải đủ [43 tệp](../../artifacts/kaggle/cir-reranker-lora/download-v5/files-kaggle.json) cùng log phiên. Đã kiểm [SHA-256](../../artifacts/kaggle/cir-reranker-lora/download-v5/SHA256SUMS) theo từng `state.json`, giá trị hữu hạn của tensor và CRC của cả hai tệp `resume.pt`. Overall trên 561 truy vấn chọn checkpoint lần lượt đạt 0,743406, 0,743403 và 0,748855 tại bước 651, 1.302 và 1.953. [Adapter được chọn](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/best/adapter_model.safetensors) khớp trọng số ở bước 1.953.

### CIRR val sau khi train xong

[Tính lại từ thứ hạng](../../artifacts/kaggle/cir-reranker-lora/download-v5/verified-cirr-4181.json) với nhãn CIRR val cục bộ cho kết quả khớp [điểm Kaggle](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/eval/final.json). Cả 4.181 danh sách 50 ứng viên Stage 1 đều khớp ID và thứ tự với [benchmark gốc](2026-12-12-cirr-shared-qwen-full-benchmark.md).

| Phương pháp | R@1 | mAP@10 | R@10 | Overall |
| --- | ---: | ---: | ---: | ---: |
| Stage 1 | 48,39% | 61,00% | 87,20% | 65,33% |
| Reranker LoRA | 56,54% | 68,18% | 90,89% | 71,86% |
| Trộn điểm gốc | 52,16% | 64,79% | 89,40% | 68,75% |
| Trộn điểm LoRA | 60,61% | 71,67% | 92,16% | 74,91% |

Trên toàn bộ val, sau trộn điểm, mAP@10 tăng 6,88 điểm phần trăm và Recall@10 tăng 2,75 điểm phần trăm. Trong 4.181 truy vấn có 561 truy vấn dùng để chọn checkpoint. Nếu chỉ tính 3.620 truy vấn còn lại, mAP@10 tăng từ 64,93% lên 71,64% và Recall@10 tăng từ 89,89% lên 92,32%.

Phiên v5 mất 7.559,23 giây theo `summary.json`, gồm 3.532,27 giây train, 1.183,93 giây đánh giá nhanh và 2.712,42 giây đánh giá cuối. Log train v5 ghi nhận VRAM tối đa 75,06 GiB và RSS tối đa 24,51 GiB. Khâu chuẩn bị offline mất 70,41 giây, gồm 54,22 giây lập index proxy. CIRR dùng lại danh sách Stage 1. Riêng rerank và trộn điểm 50 ứng viên theo batch 4 trên CIRR val mất trung bình 648,71 ms/truy vấn, P95 726,53 ms. Profiler đo RAM đỉnh 25.453,57 MiB và VRAM đỉnh 8.695,25 MiB.
