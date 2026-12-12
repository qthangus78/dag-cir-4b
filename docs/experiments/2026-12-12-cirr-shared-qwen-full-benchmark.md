# 2026-12-12 — Benchmark đầy đủ CIRR với Qwen dùng chung

- **Người chạy** Thắng, qua notebook Kaggle riêng tư.
- **Mục tiêu** Tạo vector cho hai gallery và toàn bộ query `val`, đối chiếu Stage 1, verifier Stage 2 và kết quả sau trộn điểm.
- **Commit** `08d46b9`, cây mã có thay đổi. Notebook nhúng mã và ghi SHA-256 trong manifest.
- **Cấu hình** `configs/shared_qwen_huy_phuc.yaml`, BF16, batch gallery 64, query 32, rerank 25, 4 worker đọc ảnh gallery và query. Giữ pool 50, chấm đủ 50 ứng viên mỗi truy vấn.
- **Dữ liệu** 16.939 ảnh CIRR train, 2.297 ảnh CIRR val và 4.181 query val. Chấm bằng `target_hard` của val trên gallery val.
- **Phần cứng yêu cầu** NVIDIA RTX PRO 6000, notebook riêng tư với Internet Off. Chuẩn bị checkpoint và wheel qua notebook CPU riêng.
- **Trạng thái** Kaggle hoàn tất v1 trên NVIDIA RTX PRO 6000 Blackwell Server Edition (94,97 GiB). Audit đo 3.536.942.080 tham số bằng PyTorch. Manifest ghi `fallback_mode: false` và `valid_for_submission: false` cho benchmark phát triển.

## Lệnh đã chạy

```powershell
python kaggle/build_shared_qwen_benchmark.py
kaggle kernels push -p artifacts/kaggle/cirr-shared-qwen-full-benchmark/inputs --timeout 5400
kaggle kernels push -p artifacts/kaggle/cirr-shared-qwen-full-benchmark/run --accelerator NvidiaRtxPro6000 --timeout 32400
```

CPU v1 đã chuẩn bị xong hai checkpoint và wheel. [Log chuẩn bị](https://www.kaggle.com/code/thngtrnnhquc/cirr-shared-qwen-benchmark-inputs/versions/1/log)

## Kết quả

Đã kiểm tra CRC, ID ảnh, hai ma trận embedding, vector truy vấn và tái tính metric từ ranking của đủ 4.181 query. [Log GPU](https://www.kaggle.com/code/thngtrnnhquc/cirr-shared-qwen-full-benchmark/versions/1/log) · [ZIP cục bộ](../../artifacts/kaggle/cirr-shared-qwen-full-benchmark/output-v1/cirr_shared_qwen_benchmark.zip) · [Metric tính lại](../../artifacts/kaggle/cirr-shared-qwen-full-benchmark/output-v1/verified-metrics.json)

| Xếp hạng | Recall@1 | Recall@10 | Recall@50 | mAP@10 | Overall Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 | 48,39% | 87,20% | 97,08% | 61,00% | 65,33% |
| Verifier | 49,08% | 88,09% | 97,08% | 62,26% | 66,38% |
| Trộn điểm | 52,16% | 89,40% | 97,08% | 64,79% | 68,75% |

Indexing offline mất 308,41 giây cho train và 23,10 giây cho val, với đỉnh VRAM cấp phát lần lượt là 9,537 và 9,552 GiB. Mã hóa query val mất 39,71 giây theo batch và tìm kiếm Stage 1 mất 1,99 giây. Verifier và trộn điểm mất trung bình 1,182 giây/query, p95 là 1,412 giây và đỉnh VRAM đo trong pha đó là 9.307,1 MiB. Notebook mất 6.119,82 giây trước khi đóng gói.

## Đối chiếu index của Huy

Index trong commit `b4cc6de` và Shared Qwen v1 đều là FAISS FlatIP, 2.048 chiều và phủ đúng 2.297 ID ảnh val sau khi bỏ tiền tố `cirr:img:`. Thứ tự dòng khác nhau. Khi căn theo ID, không có vector nào khớp từng phần tử. Cosine theo cặp có trung bình 0,99919 và nhỏ nhất 0,99325.

Chạy lại cả hai index với cùng vector query Shared Qwen và loại reference. Index mới tái hiện thứ tự Top 50 từ Kaggle trên cả 4.181 query. Giữa hai index, Top 1 đổi ở 132 query, và mỗi Top 50 có trung bình 49,15 ảnh chung. Overall Score Stage 1 là 65,2975% với index của Huy và 65,3288% với index mới. Hai index cho thứ hạng khác nhau nên giữ bản của Huy để tái lập baseline. [Đối chiếu chi tiết](../../artifacts/kaggle/cirr-shared-qwen-full-benchmark/output-v1/index-comparison.json)

Đã đặt hai index Shared Qwen mới vào `artifacts/cirr_val_shared_qwen_index` và `artifacts/cirr_train_shared_qwen_index`. Metadata dùng đường dẫn ảnh CIRR trên máy cục bộ. FAISS và ma trận embedding lấy nguyên bản từ ZIP. Cả hai index đã qua kiểm tra nạp và tìm kiếm thử.
