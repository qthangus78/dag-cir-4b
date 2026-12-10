# 2026-12-10 — Review schema retry trên Kaggle RTX6000

- **Người chạy:** Bảo; Codex kiểm ZIP và ghi log theo `log-experiment`.
- **Run:** `rtx6000_32b_bf16_20261209_212632`, UTC09/12 21:26:32, giờ Việt Nam10/12 04:26:32.
- **Artifact gốc:** `kaggle_results/rtx6000_32b_bf16_20261209_212632_results.zip`, SHA256 `2c11a71ee7fffd50e4fec8ea360412940c4f1c9f7e15a64e9c08c4ea6c2a59fc`. Không sửa hoặc execute source từ ZIP.
- **Commit:** không có Git trong source Dataset; sourceSHA `034baa41ec42b9ec3cb51e5c8b5643dc59e760363c226139ec35eace90195480` khớp source trong ZIP và workspace lúc kiểm.
- **Config:** `configs/offline_teacher_benchmark_v2_retry.yaml`, profile `rtx6000_32b_bf16`, schema_retries1, seed419, query_limit32, max512 output token, pixel16384/200704, batch1, greedy. Prompt v2 SHA `ae322cebde7a5db919e46430c4b90b5988fe430ff0c4dfd4741f6aa3f31b5ca0`.
- **Model:** Qwen3-VL-32B-Instruct @ `0cfaf48183f594c314753d30a4c4974bc75f3ccb`, Apache-2.0, BF16, không quantize;33.357.390.064 tham số từ metadata.
- **Dữ liệu:** CIRR train, cùng32 query/64 cặp target/distractor protocol như v2. SelectionSHA `a432270d1bcf3d1ee7daab1648e0e133e96a3712ddd12947bcdf4ac1b9b3800f`; đối chiếu từng query/candidate/instruction/nhãn trùng nhau. Không dùng PinPoint.
- **Phần cứng/môi trường:** NVIDIA RTX PRO6000 Blackwell Server Edition, một GPU; Python3.13.16 Linux, torch2.11.0+cu130, Transformers5.26.0, Accelerate1.16.0, Pillow11.3.0, huggingface-hub2.6.0, không bitsandbytes. CUDA preflight không có lỗi.
- **Model mode:** `valid_for_submission:false`, `fallback_mode:false` vì benchmark teacher offline, không phải retrieval/submission hoặc train.

## Lệnh tương đương

```text
python scripts/benchmark_cirr_teacher.py --config configs/offline_teacher_benchmark_v2_retry.yaml
  --profile rtx6000_32b_bf16 --data-dir /kaggle/input/datasets/bonguynvnl/cirr-dataset/CIRR
  --model-path /kaggle/input/datasets/bonguynvnl/cirr-teacher-qwen3vl32b/model
  --limit-queries 32 --output-dir /kaggle/working/rtx6000_32b_bf16_20261209_212632
```

## Kết quả đo

| Chỉ số | V2 không retry | V2 retry1 |
| --- | ---: | ---: |
| Khớp protocol | 49/64 (76,5625%) | 49/64 (76,5625%) |
| Positive precision protocol | 26/33 (78,788%) | 26/33 (78,788%) |
| Positive recall | 26/32 | 26/32 |
| Unknown | 2 | 2 |
| Lỗi cuối | 1 | 1 |
| Số lần sinh thêm / khôi phục | — | 1 / 0 |
| Tổng output token, gồm retry | 6304 | 6400 |
| Mean / P95 mỗi cặp (s) | 5,595 / 11,181 | 5,676 / 11,405 |
| Peak allocated / reserved (GiB) | 62,462 / 62,734 | 62,462 / 62,734 |

Retry run: dataset16,470s; checksum169,948s; nạp7,258s; warmup12,234s. Tách các chi phí này khỏi latency mỗi cặp. Không có indexing; chưa có đo RAM đỉnh liên tục. Không chạm trần output token ở bất kỳ attempt nào. Chênh lệch thời gian giữa hai lượt còn có scheduling/cache, không suy riêng tác động hệ thống từ hai lần chạy.

## Kiểm tính đúng đắn

Đã kiểm CRC ZIP, hash source/prompt, recompute mọi metric và bộ đếm retry từ JSONL. Cả64 raw output đầu giống byte với v2 không retry; cả64 kết luận cuối cũng giống v2. Valid unknown ở query1225 có1 attempt, không bị retry. Mọi lần sinh thêm đều do attempt trước lỗi cấu trúc, budget tối đa2 attempt/cặp được giữ, raw/error cuối trùng attempt cuối, tổng token đúng6400.

Chỉ query20265/candidate`train-4832-3-img0` được retry. Lần đầu99token, input607token; lần sau96token, input643token do lời nhắc định dạng. Cả hai cùng thiếu dấu mở object cho check thứ hai: `...,"condition":...` nằm sai trong array. Câu chữ evidence thay đổi nhưng JSON vẫn không hợp lệ. Toàn cặp11,080s, giữ unknown đúng thiết kế. Không regex sửa JSON hoặc dùng known_label để ép negative.

## Kết luận và thay đổi

Không có bug trong code retry/metric/GPU được chứng minh. Tính năng thực hiện đúng chính sách nhưng không sửa được lỗi cụ thể này. Không tăng budget, đổi prompt nhắc định dạng lần nữa, nới parser hoặc promote config retry làm mặc định chỉ để tăng điểm trên32 query đã xem. V1/v2/retry config và code inference teacher giữ nguyên; không cần upload code mới hoặc chạy lại cùng pilot.

Chỉ cập nhật log và hướng dẫn phản ánh kết quả thực tế. Nếu tiếp tục đánh giá v2, ưu tiên cấu hình không retry; giới hạn kết luận ở development/protocol agreement, không phải semantic label accuracy. Muốn tạo dữ liệu full cần kiểm chứng độc lập theo nhóm ảnh và đánh giá chất lượng semantic/student, không lặp tối ưu cùng32 query. Chưa có kết quả T4 x2.

File kiểm chứng: `outputs/kaggle_retry_review.json`. Bằng chứng runtime trong ZIP mạnh hơn việc chỉ chạy lại unit test với cùng code; không thay code thực thi nên không chạy lại suite/GPU không cần thiết. Các kiểm tra CRC/hash/64 cặp/metrics/attempt accounting đều PASS. Giữ nguyên cả ba ZIP kết quả.
