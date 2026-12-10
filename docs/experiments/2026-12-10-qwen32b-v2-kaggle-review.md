# 2026-12-10 — Review prompt v2 teacher 32B trên Kaggle

- **Người chạy:** Bảo; Codex đọc ZIP và ghi log theo `log-experiment`.
- **Run:** `rtx6000_32b_bf16_20261209_210151` (UTC09/12 21:01:51, giờ Việt Nam10/12 04:01:51).
- **Artifact:** `kaggle_results/rtx6000_32b_bf16_20261209_210151_results.zip`, SHA256 `8ef780303e6210f506f5952e9914de25f62d173a9aed76495317aef258feb83c`.
- **Commit:** artifact không có Git; không gán HEAD local cho lượt Kaggle. SourceSHA `57dee1fb31c198d3c74b17f39d4814d7707f0c41b7da62a6eab1d8959260b9a9` khớp source trong ZIP. Không execute source tải về.
- **Model:** Qwen3-VL-32B-Instruct @ `0cfaf48183f594c314753d30a4c4974bc75f3ccb`, Apache-2.0, BF16,33.357.390.064 tham số theo metadata, không quantize.
- **Config:** `configs/offline_teacher_benchmark_v2.yaml`, seed419, query_limit override32, prompt `cir-condition-judge-v2` SHA `ae322cebde7a5db919e46430c4b90b5988fe430ff0c4dfd4741f6aa3f31b5ca0`, max512 output token, pixel16384/200704, batch1/greedy.
- **Dữ liệu:** CIRR train,32 query/64 cặp target và distractor protocol. Không dùng PinPoint. SelectionSHA `a432270d1bcf3d1ee7daab1648e0e133e96a3712ddd12947bcdf4ac1b9b3800f` và từng query/candidate/instruction/nhãn trùng v1.
- **Phần cứng:** RTX PRO6000 Blackwell Server Edition, một GPU, CUDA preflight PASS.
- **Môi trường:** Python3.13.16 Linux, torch2.11.0+cu130, Transformers5.26.0, Accelerate1.16.0, Pillow11.3.0, huggingface-hub2.6.0; không bitsandbytes. Cùng phiên bản v1.
- **Chế độ:** `valid_for_submission:false`, `fallback_mode:false`: benchmark teacher offline, không phải retrieval/submission hoặc train.

## Lệnh tương đương

```text
python scripts/benchmark_cirr_teacher.py --config configs/offline_teacher_benchmark_v2.yaml
  --profile rtx6000_32b_bf16 --data-dir /kaggle/input/datasets/bonguynvnl/cirr-dataset/CIRR
  --model-path /kaggle/input/datasets/bonguynvnl/cirr-teacher-qwen3vl32b/model
  --limit-queries 32 --output-dir /kaggle/working/rtx6000_32b_bf16_20261209_210151
```

## Kết quả đo lại từ JSONL

| Chỉ số | V1 | V2 |
| --- | ---: | ---: |
| Khớp protocol | 48/64 (75%) | 49/64 (76,5625%) |
| Positive precision protocol | 26/35 (74,286%) | 26/33 (78,788%) |
| Positive recall | 26/32 (81,25%) | 26/32 (81,25%) |
| Distractor được đánh positive | 9 | 7 |
| Target được đánh negative | 5 | 6 |
| Unknown | 2 | 2 |
| Schema/consistency error | 1 | 1 |
| Mean / P95 mỗi cặp (s) | 5,034 / 6,504 | 5,595 / 11,181 |
| Peak allocated / reserved (GiB) | 62,419 / 62,658 | 62,462 / 62,734 |

V2: chuẩn bị dataset15,984s; checksum snapshot266,961s; nạp7,280s; warmup11,908s. Không có indexing. Các số này tách khỏi latency theo cặp. Không đo RAM đỉnh liên tục, chỉ có heartbeat RSS. Tổng input36427token, output6304token; không chạm trần512. Mức tăng P95 không chứng minh do một yếu tố duy nhất; decode dài, scheduling và chi tiết workload đều có thể ảnh hưởng.

Đã kiểm CRC ZIP, hash source/prompt, tính lại mọi metric; report khớp64 dòng. Paired comparison:45 cặp cả hai khớp,12 cả hai không khớp,4 chỉv2 khớp,3 chỉv1 khớp. Tăng một cặp trên tập development đã xem chưa chứng minh cải thiện tổng quát. Negative vẫn là distractor theo protocol, không phải semanticnonmatch đã xác minh.

## Lỗi cần xử lý

Query20265 negative: model sinh JSON thiếu dấu mở object ở check thứ hai. Chỉ99token, chưa chạm trần; tăng token budget không giải quyết bằng chứng lỗi này. Validator chuyển unknown đúng thiết kế bảo thủ. Query1225 negative: model trả unknown hợp lệ vì không xác định chất liệu; không nên ép kết luận hoặc thử lại để tăng coverage.

Không có lỗi GPU, fallback, sai config, thiếu weights hay metric tính sai. Không sửa nhãn/JSON bằng tay, không tiếp tục chỉnh prompt ngữ nghĩa theo từng ví dụ. Giữ v1/v2 gốc và mặc định v1.

## Thay đổi công cụ

Thêm config riêng `offline_teacher_benchmark_v2_retry.yaml`, `schema_retries:1`. Chỉ thử lại khi JSON/schema hoặc label-status không hợp lệ; không thử lại khi output hợp lệ nhưng unknown/bất đồng protocol. Model nhận lại cùng ảnh/câu sửa và lời nhắc định dạng chung, không thấy nhãn chuẩn hoặc parse error có nội dung nhãn. Chọn output hợp lệ đầu tiên, không best-of theo ground truth.

Lưu mọi `attempts` (raw, lỗi, token/grid), tổng token và số lượt khôi phục; latency đo cả retry. Nếu hết lượt vẫn lỗi thì unknown. `schema_errors` trong report mới là lỗi cuối; `initial_schema_errors` giữ lỗi ban đầu để không che lỗi. V1/v2 không có trường retry nên vẫn0; phiên bản này không thay model/weights/dependencies và chưa chạy retry trên GPU Kaggle. Chỉ cần code/notebook, không upload lại các Dataset lớn.

Kiểm thử retry dùng callback giả và fixture lỗi cấu trúc, không phải kết quả neural. Không dự đoán hoặc báo precision đã cải thiện nhờ retry. File phân tích: `outputs/kaggle_v2_review.json`. Giữ nguyên cả hai ZIP. Bước tiếp theo cần kiểm chứng độc lập theo nhóm ảnh trước khi tạo nhãn full; không dùng lại32query như audit chưa xem.

Kiểm tra cuối:86 unit test PASS (`outputs/teacher_v2_review_tests.log`), audit compliance PASS và `git diff --check` sạch. Gói code mới `outputs/kaggle_teacher_v2_review_v4/cirr_code.zip`; không đổi model/dataset/dependencies. Không commit hoặc push.
