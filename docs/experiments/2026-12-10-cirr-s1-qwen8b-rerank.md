# 2026-12-10 — Rerank Qwen8B trên pool CIRR S1 v4

- **Người chạy** Codex trên Kaggle `thngtrnnhquc`.
- **Mục tiêu** Chấm toàn bộ pool S1 đã khóa và chọn tám ảnh mỗi query để rà thủ công.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây Git có thay đổi. Manifest ghi hash mã đóng gói và manifest S1.
- **Dữ liệu** 1.200 query CIRR train đã khóa, 20 ảnh mỗi query từ S1 v4. [Log S1 v4](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-vl-mllm-s1-1200/versions/4/log)
- **Cấu hình** `Qwen/Qwen3-VL-Reranker-8B` revision `b212dc8c91a8164aef1ea2de9c1a867611e75c04`, BF16, batch 8, RTX PRO 6000 yêu cầu bởi cấu hình. Notebook GPU riêng tư, tắt Internet và chấm nghiêm ngặt bằng model đã ghim. [Model card](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B)
- **Trạng thái xuất** `valid_for_submission: false`, `train_eligible: false`. Lượt này tạo ứng viên rà ảnh bằng mô hình vượt trần 4B. [ADR](../decisions/0005-cirr-s1-offline-review.md)

## Lệnh đã chạy

Builder và watcher đã được khôi phục để chạy lại rerank Qwen8B. ZIP bàn giao đã kiểm nằm tại `artifacts/kaggle/cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip`. [Lệnh hiện hành và cách xác minh ZIP](../research/cir-labeling-kaggle.md#1-mining-s1-và-rerank-qwen8b)

```powershell
python kaggle/build_cir_s1_mining_notebooks.py --bundle-dir artifacts/kaggle/cirr-s1-mining-qwen8b --s1-manifest artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1/manifest.json --rerank-batch-size 8
kaggle kernels push -p artifacts/kaggle/cirr-s1-mining-qwen8b/inputs-rerank --timeout 3600
python -u kaggle/watch_cir_s1_mining.py --bundle-dir artifacts/kaggle/cirr-s1-mining-qwen8b --s1-version 4 --inputs-rerank-version 1
kaggle kernels output thngtrnnhquc/cirr-bge-s1-qwen-rerank-8b-1200/1 -p artifacts/kaggle/cirr-s1-mining-qwen8b/download --file-pattern '^cirr-s1-mining-review\.zip$' --page-size 100
```

## Kết quả

- Notebook chuẩn bị weights v1 hoàn tất. Notebook chấm v1 chuyển sang `RUNNING` lúc 12:32:50 giờ Việt Nam theo watcher. [Log chuẩn bị weights](https://www.kaggle.com/code/thngtrnnhquc/cirr-mining-rerank-8b-inputs/versions/1/log) · [Log chấm v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-s1-qwen-rerank-8b-1200/versions/1/log)
- 100 unittest cục bộ qua. Kiểm tra thử xuất và đọc ZIP bằng điểm giả lập trên pool thật cho đủ 1.200 query, 24.000 cặp và 9.600 dòng shortlist.
- Log trực tiếp xác nhận RTX PRO 6000 Blackwell Server Edition với 94,97 GiB VRAM. Qwen8B nạp trong 149,3 giây, đếm thực tế 8.767.123.696 tham số. Query đầu tiên hoàn tất trong 12,2 giây. Mốc kiểm tra đầu phiên xác nhận 25/1.200 query, tương ứng 500 cặp, hoàn tất trong 137,9 giây kể từ khi bắt đầu chấm.
- Manifest v1 xác nhận hoàn tất 1.200 query, 24.000 cặp chấm và 9.600 dòng shortlist. Thời gian chấm 5.295,36 giây, thời gian nạp model 149,30 giây và VRAM cấp phát đỉnh 21,98 GiB trên RTX PRO 6000 Blackwell Server Edition. [Output Kaggle v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-bge-s1-qwen-rerank-8b-1200/versions/1/output)

## Đối chiếu Recall@1 và Recall@8 trên cùng 1.200 query

Dùng `python -` trong `.venv` gọi `verify_zip` trên `artifacts/kaggle/cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip` (SHA-256 `a7d9a5dbf28fa39a8a08e019092a9c81d983bd78999477970e48fbe2e0fe0f31`). Phép kiểm xác nhận CSV khớp JSONL và quy tắc chọn 6+2. Đối chiếu từng `target_hard` theo `pairid` trong `data/CIRR/captions/cap.rc2.train.json` và xác nhận danh sách 20 ứng viên của từng query khớp pool S1 v4.

| Cách lấy 8 ảnh | Recall@1 | Recall@8 | Vào top 8 so với S1 | Rời top 8 so với S1 |
| :--- | ---: | ---: | ---: | ---: |
| S1 v4 | 34,50% (414/1.200) | 75,00% (900/1.200) | — | — |
| Top 8 theo điểm Qwen8B | 44,08% (529/1.200) | 83,17% (998/1.200) | 116 | 18 |
| Shortlist 6 Qwen + 2 S1 đã xuất | 44,08% (529/1.200) | 82,25% (987/1.200) | 106 | 19 |

So với S1, Qwen đưa ảnh đích lên hạng 1 ở 231 query và làm ảnh đích rời hạng 1 ở 116 query. Hai cách chọn theo Qwen có cùng ảnh đứng đầu ở cả 1.200 query. Shortlist 6+2 có 967 hit từ sáu suất Qwen và thêm 20 hit từ hai suất S1. Top 10 theo điểm Qwen đạt 1.017/1.200 (84,75%).
