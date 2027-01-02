# 2026-12-10 — Truy hồi bằng S1 và xếp hạng lại bằng Qwen8B trên 1.200 truy vấn CIRR train

S1 v4 lấy 20 ảnh cho mỗi truy vấn từ thư viện 16.939 ảnh. Qwen8B chấm lại 24.000 cặp truy vấn–ảnh. Nhóm xuất 9.600 cặp để rà nhãn, mỗi truy vấn gồm sáu ảnh theo điểm Qwen8B và hai ảnh bổ sung từ S1.

| Cách chọn | Số truy vấn có ảnh đích trong top 8 | Recall@8 |
| --- | ---: | ---: |
| S1 v4 | 900/1.200 | 75,00% |
| Qwen8B | 998/1.200 | 83,17% |
| Danh sách đã xuất theo quy tắc 6+2 | 987/1.200 | 82,25% |

## Truy hồi ứng viên bằng S1

- **Phiên chạy** Kaggle `thngtrnnhquc`.
- **Mục tiêu** Tạo shortlist tám ảnh mỗi query để chuẩn bị pseudo-label.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây Git có thay đổi. Notebook ghi hash mã đóng gói trong `run_config.source_snapshot`.
- **Dữ liệu** 1.200 query CIRR train theo đúng thứ tự trong snapshot `cir-dsg-labels-8b-full` v1, SHA-256 `8f3c07f7f22f01dfeee54acc0d07dd7c24ab394af9abb1762bc866cf2210f85b`. Gallery train có 16.939 ảnh theo metadata cục bộ.
- **Cấu hình** BGE-VL-MLLM-S1 `455ac20c111813fbb263dd0f22d47d173a971582`. Qwen3-VL-Reranker-2B `4bd860ac4f15ad1897a214615cccc700f8f71818`. V2 dùng hai T4, batch 8 và FP16. V3 và lượt Generalist Gaming Agent yêu cầu RTX PRO 6000, BF16 và batch S1 12. Các cấu hình dùng FAISS FlatIP và weights công khai.
- **Trạng thái xuất** `valid_for_submission: false`, `train_eligible: false`. Artifact để rà ứng viên từ split train. [ADR](../decisions/0005-cirr-s1-offline-review.md)

### Lệnh đã chạy

Builder và watcher đã được khôi phục cho luồng S1 → Qwen8B. Manifest S1 v4 đã đối chiếu nằm tại `artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1/manifest.json`. [Lệnh hiện hành](../research/cir-labeling-kaggle.md#1-mining-s1-và-rerank-qwen8b)

```powershell
python kaggle/build_cir_s1_mining_notebooks.py --bundle-dir artifacts/kaggle/cirr-s1-mining --s1-batch-size 12 --rerank-batch-size 8
kaggle kernels push -p artifacts/kaggle/cirr-s1-mining/s1 --accelerator NvidiaRtxPro6000 --timeout 32400
python kaggle/build_cir_s1_mining_notebooks.py --bundle-dir artifacts/kaggle/cirr-s1-mining --s1-batch-size 8 --rerank-batch-size 8
kaggle kernels push -p artifacts/kaggle/cirr-s1-mining/s1 --accelerator NvidiaTeslaT4 --timeout 32400
python kaggle/watch_cir_s1_mining.py --bundle-dir artifacts/kaggle/cirr-s1-mining --s1-version 2 --experiment-log docs/experiments/2026-12-10-cirr-s1-mining-qwen8b.md
python kaggle/build_cir_s1_mining_notebooks.py --bundle-dir artifacts/kaggle/cirr-s1-mining-rtx-pro-6000 --s1-batch-size 12 --rerank-batch-size 8
kaggle kernels push -p artifacts/kaggle/cirr-s1-mining-rtx-pro-6000/s1 --accelerator NvidiaRtxPro6000 --timeout 32400
kaggle kernels push -p artifacts/kaggle/cirr-s1-mining-rtx-pro-6000/probe --accelerator NvidiaRtxPro6000 --timeout 300
python kaggle/build_cir_s1_mining_notebooks.py --bundle-dir artifacts/kaggle/cirr-s1-mining-generalist --s1-batch-size 12 --rerank-batch-size 8
kaggle kernels push -p artifacts/kaggle/cirr-s1-mining-generalist/inputs-s1 --timeout 3600
kaggle kernels push -p artifacts/kaggle/cirr-s1-mining-generalist/inputs-rerank --timeout 3600
python kaggle/watch_cir_s1_mining.py --bundle-dir artifacts/kaggle/cirr-s1-mining-generalist --inputs-s1-version 1 --inputs-rerank-version 1 --experiment-log docs/experiments/2026-12-10-cirr-s1-mining-qwen8b.md
```

### Kết quả

- S1 v1 yêu cầu RTX PRO 6000, nhưng runtime thấy GPU với 14,56 GiB. Đã tải model rồi hết VRAM ở batch query đầu tiên, chưa xuất embeddings. [Log v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-vl-mllm-s1-1200/versions/1/log)

- S1 v2 nhận hai Tesla T4, mỗi GPU có 14,56 GiB. Model đã nạp và batch đầu encode 8/1.200 query trong 27,7 giây kể từ lúc bắt đầu encode query. Thời gian cả lô, chi phí indexing, số tham số và VRAM đang chờ manifest. [S1 trên Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-vl-mllm-s1-1200)
- S1 v3 có kiểm GPU trước khi cài dependency. Kaggle vẫn cấp hai Tesla T4 và notebook dừng ở bước kiểm GPU. [Log v3](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-vl-mllm-s1-1200/versions/3/log)
- Preflight riêng tư theo cấu hình Generalist Gaming Agent nhận NVIDIA RTX PRO 6000 Blackwell Server Edition với 101.973.819.392 byte VRAM. Phép nhân ma trận BF16 thành công với PyTorch 2.11.0+cu130 và CUDA 13.0. [Log preflight](https://www.kaggle.com/code/thngtrnnhquc/cirr-mining-rtx6000-probe/log)
- Hai notebook chuẩn bị đã tải đúng revision BGE và Qwen, mỗi notebook lưu 11 wheel tương thích với Python 3.13. Lượt mining GPU gắn output tương ứng và tắt Internet.

<!-- s1-result -->
- S1 v4 hoàn tất 1.200 query và 16.939 ảnh trên RTX PRO 6000 Blackwell Server Edition. Encode query mất 380,8 giây, indexing offline 4.339,2 giây và tìm top 20 mất 9,8 giây. Model có 7.566.264.320 tham số theo manifest. [Log v4](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-vl-mllm-s1-1200/versions/4/log)
<!-- s1-result -->

<!-- rerank-result -->
- Đã dừng watcher rerank T4. Watcher RTX kết thúc khi log S1 v4 còn ở trạng thái `RUNNING`, không có biên nhận khởi chạy Qwen2B. Pool S1 v4 được dùng tiếp cho lượt chấm toàn bộ bằng Qwen8B.
<!-- rerank-result -->

- Unit test cục bộ qua 103 ca, gồm ba ca kiểm chọn suất 6+2, thứ tự khi hòa điểm và dữ liệu lỗi. Kiểm thử xuất và đọc lại ZIP với reranker giả lập qua đủ 1.200 query và 9.600 dòng.

### Kiểm lại Recall@8 của S1 v4

Đếm lại trên CPU bằng Python 3.13.5 (`python -`), dùng `queries.jsonl`, `s1_top20.jsonl` và `manifest.json` trong `artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1/`. SHA-256 của hai file JSONL khớp manifest, hai file có cùng 1.200 ID truy vấn duy nhất và mỗi truy vấn có 20 ứng viên khác nhau theo `s1_rank`. Ghép `original_query_id` với `pairid` trong `data/CIRR/captions/cap.rc2.train.json`. Toàn bộ `anchor_positive` khớp `target_hard` gốc. Một query được tính là hit ở K nếu ảnh `target_hard` có thứ hạng từ 1 đến K.

| Độ đo | Số query có ảnh đích | Recall |
| :--- | ---: | ---: |
| Recall@8 | 900/1.200 | 75,00% |
| Recall@10 | 939/1.200 | 78,25% |
| Recall@20 | 1.036/1.200 | 86,33% |
| Recall@25 | 1.062/1.200 | 88,50% |

Trong 300 query trượt top 8, 136 query có ảnh đích ở hạng 9–20 và 164 query vắng ảnh đích trong top 20. Phạm vi số đo là xếp hạng S1 gốc trên lô CIRR train đã khóa, trước rerank Qwen8B.

### Mở rộng xếp hạng S1 v4 đến top 25

Đã tải `query_embeddings.npy`, `gallery_index/gallery.faiss` và `gallery_index/index_metadata.json` của Kaggle S1 v4 vào thư mục artifact trên. Chạy `python -` trong `.venv` với FAISS 1.16.0 trên CPU. Chuẩn hóa L2 từng embedding truy vấn như `OfflineVectorIndex.search`, lấy 31 kết quả thô (`25 + 1 + 5`), loại ảnh tham chiếu rồi lấy 25 ảnh đầu. Thứ tự 20 ảnh đầu khớp file gốc ở cả 1.200 query.

Trong 164 query trượt top 20, top 25 tìm thêm 26 ảnh đích khác nhau. Hạng 21, 22, 23, 24 và 25 lần lượt có 6, 5, 6, 3 và 6 ảnh đích. Một ảnh đích đồng điểm ở ranh giới hạng 25–26 được FAISS xếp hạng 25. Còn 138 query vắng ảnh đích trong top 25.

## Xếp hạng lại bằng Qwen8B

- **Phiên chạy** Kaggle `thngtrnnhquc`.
- **Mục tiêu** Chấm toàn bộ pool S1 đã khóa và chọn tám ảnh mỗi query để rà thủ công.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây Git có thay đổi. Manifest ghi hash mã đóng gói và manifest S1.
- **Dữ liệu** 1.200 query CIRR train đã khóa, 20 ảnh mỗi query từ S1 v4. [Log S1 v4](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-vl-mllm-s1-1200/versions/4/log)
- **Cấu hình** `Qwen/Qwen3-VL-Reranker-8B` revision `b212dc8c91a8164aef1ea2de9c1a867611e75c04`, BF16, batch 8, RTX PRO 6000 yêu cầu bởi cấu hình. Notebook GPU riêng tư, tắt Internet và chấm nghiêm ngặt bằng model đã ghim. [Model card](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B)
- **Trạng thái xuất** `valid_for_submission: false`, `train_eligible: false`. Lượt này tạo ứng viên rà ảnh bằng mô hình vượt trần 4B. [ADR](../decisions/0005-cirr-s1-offline-review.md)

### Lệnh đã chạy

Builder và watcher đã được khôi phục để chạy lại rerank Qwen8B. ZIP bàn giao đã kiểm nằm tại `artifacts/kaggle/cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip`. [Lệnh hiện hành và cách xác minh ZIP](../research/cir-labeling-kaggle.md#1-mining-s1-và-rerank-qwen8b)

```powershell
python kaggle/build_cir_s1_mining_notebooks.py --bundle-dir artifacts/kaggle/cirr-s1-mining-qwen8b --s1-manifest artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1/manifest.json --rerank-batch-size 8
kaggle kernels push -p artifacts/kaggle/cirr-s1-mining-qwen8b/inputs-rerank --timeout 3600
python -u kaggle/watch_cir_s1_mining.py --bundle-dir artifacts/kaggle/cirr-s1-mining-qwen8b --s1-version 4 --inputs-rerank-version 1
kaggle kernels output thngtrnnhquc/cirr-bge-s1-qwen-rerank-8b-1200/1 -p artifacts/kaggle/cirr-s1-mining-qwen8b/download --file-pattern '^cirr-s1-mining-review\.zip$' --page-size 100
```

### Kết quả

- Notebook chuẩn bị weights v1 hoàn tất. Notebook chấm v1 chuyển sang `RUNNING` lúc 12:32:50 giờ Việt Nam theo watcher. [Log chuẩn bị weights](https://www.kaggle.com/code/thngtrnnhquc/cirr-mining-rerank-8b-inputs/versions/1/log) · [Log chấm v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-s1-qwen-rerank-8b-1200/versions/1/log)
- 100 unittest cục bộ qua. Kiểm tra thử xuất và đọc ZIP bằng điểm giả lập trên pool thật cho đủ 1.200 query, 24.000 cặp và 9.600 dòng shortlist.
- Log trực tiếp xác nhận RTX PRO 6000 Blackwell Server Edition với 94,97 GiB VRAM. Qwen8B nạp trong 149,3 giây, đếm thực tế 8.767.123.696 tham số. Query đầu tiên hoàn tất trong 12,2 giây. Mốc kiểm tra đầu phiên xác nhận 25/1.200 query, tương ứng 500 cặp, hoàn tất trong 137,9 giây kể từ khi bắt đầu chấm.
- Manifest v1 xác nhận hoàn tất 1.200 query, 24.000 cặp chấm và 9.600 dòng shortlist. Thời gian chấm 5.295,36 giây, thời gian nạp model 149,30 giây và VRAM cấp phát đỉnh 21,98 GiB trên RTX PRO 6000 Blackwell Server Edition. [Output Kaggle v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-s1-qwen-rerank-8b-1200/versions/1/output)

### Đối chiếu Recall@1 và Recall@8 trên cùng 1.200 query

Dùng `python -` trong `.venv` gọi `verify_zip` trên `artifacts/kaggle/cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip` (SHA-256 `a7d9a5dbf28fa39a8a08e019092a9c81d983bd78999477970e48fbe2e0fe0f31`). Phép kiểm xác nhận CSV khớp JSONL và quy tắc chọn 6+2. Đối chiếu từng `target_hard` theo `pairid` trong `data/CIRR/captions/cap.rc2.train.json` và xác nhận danh sách 20 ứng viên của từng query khớp pool S1 v4.

| Cách lấy 8 ảnh | Recall@1 | Recall@8 | Vào top 8 so với S1 | Rời top 8 so với S1 |
| :--- | ---: | ---: | ---: | ---: |
| S1 v4 | 34,50% (414/1.200) | 75,00% (900/1.200) | — | — |
| Top 8 theo điểm Qwen8B | 44,08% (529/1.200) | 83,17% (998/1.200) | 116 | 18 |
| Shortlist 6 Qwen + 2 S1 đã xuất | 44,08% (529/1.200) | 82,25% (987/1.200) | 106 | 19 |

So với S1, Qwen đưa ảnh đích lên hạng 1 ở 231 query và làm ảnh đích rời hạng 1 ở 116 query. Hai cách chọn theo Qwen có cùng ảnh đứng đầu ở cả 1.200 query. Shortlist 6+2 có 967 hit từ sáu suất Qwen và thêm 20 hit từ hai suất S1. Top 10 theo điểm Qwen đạt 1.017/1.200 (84,75%).
