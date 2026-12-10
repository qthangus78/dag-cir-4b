# 2026-12-10 — Review audit teacher32B trên512 nhóm ảnh

- **Người chạy:** Bảo; Codex kiểm artifact và ghi log theo `log-experiment`.
- **Run:** `group_audit_rtx6000_32b_bf16_20261209_221031`, UTC09/12 22:10:31, giờ Việt Nam10/12 05:10:31.
- **Artifact gốc:** `kaggle_results/group_audit_rtx6000_32b_bf16_20261209_221031_results.zip`, SHA256 `5a1eb9f022cf48eef353a6ee9e347e654756a682b16fd332b5f92891c247ed8f`. Giữ nguyên ZIP, không thực thi source đi kèm.
- **Commit:** Dataset source không chứa Git; không xác định commit/cây Git lúc chạy. Runner SHA256 `143c0be68b6aa5a844ffa185773b6ee9e4dfe1386be6f52a24f7f8f340ee75e5` khớp source trong ZIP và workspace lúc review.
- **Config:** `configs/teacher_group_audit.yaml`, profile `rtx6000_32b_bf16`, seed419, prompt v2, greedy, trần512 output token, min/max pixels16384/200704, schema_retries0. Không giới hạn lại số query qua CLI.
- **Model:** Qwen3-VL-32B-Instruct @ `0cfaf48183f594c314753d30a4c4974bc75f3ccb`, Apache-2.0, BF16, không quantize,33.357.390.064 tham số theo metadata. Chỉ teacher xử lý dữ liệu offline theo ADR0007, không thuộc pipeline inference cuối≤4B.
- **Dữ liệu:** CIRR train,512 nhóm liên thông khác nhau, mỗi nhóm1 query với1 target và1 distractor protocol:1024 cặp. Không dùng PinPoint. Manifest SHA256 `88239cf079846e34fd8a30ddfceb3eab45c8255e39a701e90df2003def9f85c4`; selection SHA256 `9aa932a896ccac0eac868c70d85ec702e7b1d653961b2c49d803a585c8df7f77`.
- **Phần cứng/môi trường:** NVIDIA RTX PRO6000 Blackwell Server Edition, một GPU96GB; Python3.13.16, torch2.11.0+cu130, Transformers5.26.0, Accelerate1.16.0, Pillow11.3.0, huggingface-hub2.6.0. Internet OFF, hub kernels tắt, toàn bộ tham số trên CUDA.
- **Model mode:** `valid_for_submission:false`, `fallback_mode:false`: benchmark teacher offline, không phải output retrieval/submission.

## Lệnh tương đương

```text
python scripts/benchmark_cirr_teacher.py --config configs/teacher_group_audit.yaml
  --profile rtx6000_32b_bf16 --data-dir /kaggle/input/datasets/bonguynvnl/cirr-dataset/CIRR
  --model-path /kaggle/input/datasets/bonguynvnl/cirr-teacher-qwen3vl32b/model
  --output-dir /kaggle/working/group_audit_rtx6000_32b_bf16_20261209_221031
```

## Kết quả đo

| Chỉ số protocol | Giá trị |
| --- | ---: |
| Khớp toàn bộ, tính unknown vào mẫu số | 801/1024 (78,2227%) |
| Khớp trên các cặp có quyết định | 801/977 (81,9857%) |
| Positive precision | 379/449 (84,4098%) |
| Positive recall, tính unknown vào mẫu số | 379/512 (74,0234%) |
| Coverage | 977/1024 (95,4102%) |
| Unknown | 47:43 lỗi và4 unknown hợp lệ |
| Lỗi cú pháp JSON / label-status mâu thuẫn | 38 /5 |
| Retry / chạm trần512 token | 0 /0 |
| Tổng output token | 100056 |

| Nhãn protocol | Dự đoán positive | Dự đoán negative | Unknown |
| --- | ---: | ---: | ---: |
| Positive | 379 | 106 | 27 |
| Negative | 70 | 422 | 20 |

Các negative là distractor suy từ nhóm CIRR, không phải nhãn người xác nhận rằng ảnh chắc chắn sai về ngữ nghĩa. Vì vậy84,41% không phải precision semantic trên gallery chưa gán nhãn.512 nhóm là đơn vị lấy mẫu; hai cặp trong cùng nhóm không phải hai mẫu độc lập. Không so78,22% với49/64 của development như một mức tăng do batch: tập khác nhau và development đã được xem.

| Hiệu năng | Giá trị |
| --- | ---: |
| Batch thực tế / số batch | 16 /64 |
| Inference wall-time, cộng từng batch một lần | 904,039s (15 phút04s) |
| Throughput | 1,13269 cặp/s |
| Mean / P95 hoàn tất batch chung cho từng cặp | 14,126 /18,994s |
| Peak PyTorch allocated / reserved khi audit | 67,073 /68,213GiB |
| OOM / batch phải chia nhỏ | 0 /0 |
| Chuẩn bị dữ liệu / checksum weights / nạp model | 339,448 /186,548 /7,328s |
| Calibration development / warmup development | 54,202 /17,215s |

Không chia latency của một cặp cho16 rồi gọi là latency truy vấn. Throughput dùng tổng904,039s; không cộng1024 latency trùng theo batch. Không có indexing offline trong benchmark này. Không đo RAM đỉnh liên tục hoặc VRAM toàn hệ thống.

## Hiệu chỉnh batch bằng development

| Batch | Thời gian thử (s) | Peak allocated (GiB) | Peak reserved (GiB) | Free sau batch (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 2 | 13,340 | 62,752 | 62,895 | 31,422 |
| 4 | 9,398 | 63,357 | 63,551 | 30,765 |
| 8 | 13,170 | 64,538 | 64,859 | 29,457 |
| 16 | 17,211 | 67,073 | 67,730 | 26,586 |

Chọn16 đúng chính sách đã khóa: batch lớn nhất trong[2,4,8,16] vượt qua giới hạn allocated≤86GiB và free-after≥6GiB.86GiB là trần an toàn, không phải mục tiêu phải dùng hết. Lượt này chưa thử32/48/64 nên chưa kết luận batch tối ưu hoặc thông lượng cực đại. Mỗi size chỉ một lần trên development; không dùng các thời gian này làm benchmark ổn định so sánh size. Không đổi policy/manifest sau khi xem audit rồi mô tả lượt mới như kiểm chứng chưa từng xem.

## Kiểm tính đúng đắn và lỗi

Đối chiếu CRC, hash source/prompt/config/manifest; nạp lại CIRR train với guard; dựng lại đồ thị, kiểm14398 hash ảnh context và selection digest. Đối chiếu toàn bộ thứ tự cặp, ID, instruction, nguồn nhãn và reference với dữ liệu local. Parse lại raw theo parser workspace; recompute confusion, metric, attempts, token và thời gian từng batch. Bằng chứng kiểm máy ở `outputs/kaggle_group_audit_review.json`.

38 lỗi JSON và5 lỗi consistency được giữ unknown đúng thiết kế, không phải OOM hoặc cắt token. Bốn lỗi consistency là positive có check chưa thỏa; một lỗi là negative không có check violated. Ví dụ query18784: model ghi positive nhưng một check lại violated. Một số JSON bỏ dấu mở object cho check tiếp theo; không tự chèn dấu hoặc dùng nhãn protocol để chọn kết luận. Tổng47 unknown gồm4 câu trả lời unknown hợp lệ; không nhầm toàn bộ47 là lỗi parser.

## Kết luận và bước tiếp theo

Batch16 chạy ổn định trên RTX96GB; chưa tìm thấy lỗi triển khai cần sửa trong runner, parser hoặc metric. Giữ nguyên code thực thi, notebook, manifest và policy. Chỉ cập nhật tài liệu/kết quả; không cần upload lại Dataset code, ảnh, weights hoặc dependencies và không cần chạy lại cùng audit.

Chưa có bằng chứng đủ để coi toàn bộ nhãn teacher là nhãn sạch dùng train. Trước khi mở rộng, cần đánh giá tác động dữ liệu teacher lên student bằng ablation trên CIRR val, giữ nguyên các nhãn gốc và giữ các nhóm audit đã reserve ngoài train. Không biến distractor protocol thành semantic negative tự động. Audit này đã được xem; mọi chỉnh phương pháp sau đó phải khai báo rõ tập đã-xem và dùng kiểm chứng mới hoặc validation student phù hợp.

Nếu tối ưu tiếp tốc độ, thử batch lớn hơn bằng development trong một benchmark riêng, giữ nguyên ảnh/prompt/token/dtype. Không chỉnh manifest audit hiện tại. Chưa có kết quả T4x2, nhãn semantic độc lập cho gallery mới, hoặc điểm retrieval sau train student. Vì không sửa code thực thi, không chạy lại GPU/unit suite không cần thiết; kiểm artifact và đối chiếu dữ liệu thật là kiểm chứng cho review này.
