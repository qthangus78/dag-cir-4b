# 2026-12-10 — So cặp student gốc và student có teacher trên Kaggle

- **Người chạy:** Bảo; Codex kiểm ZIP, dữ liệu và tính lại kết quả theo `log-experiment`.
- **Câu hỏi:** positive bổ sung từ teacher có giúp DAG student cải thiện trên full CIRR val?
- **Run:** `student_ablation_20261210_090055`, UTC10/12 09:00:55, giờ Việt Nam16:00:55.
- **Artifact gốc:** `kaggle_results/student_ablation_20261210_090055_results.zip`,231715188byte, SHA256 `055951313eefb3e50c6c9b582dbc09a92cbb2786375105b9223ba7d929c2ec4b`. Giữ nguyên ZIP, không thực thi source đi kèm.
- **Commit:** không xác định: source Dataset không có Git.14 source hash/snapshot đều khớp workspace lúc review. Command thực tế dùng mount `cirr-code`; không suy tên gói khác từ lịch sử chat.
- **Config:** `configs/student_teacher_ablation.yaml` + `configs/student_teacher_labeling.yaml`, không có override thay đổi phương pháp. Three paired seeds42/43/44,8 epoch cố định, batch256, lr0.0002, weight_decay0.01, temperature0.05, teacher weight0.25, native blend0.55. Primary checkpoint là epoch cuối, không chọn epoch/seed tốt nhất.
- **Dữ liệu:**3416 ảnh/5432 query CIRR train sau reserve audit5115 ảnh/7833 query và loại14 component trùng byte với val. Mine1024 query ×3 candidate unjudged. Val đầy đủ2297 ảnh/4181 query,67 component cho bootstrap. Không dùng PinPoint.
- **Model:** BGE-VL-large frozen @ `40fb48217f521df22a2a5bf15edd52ed1146ef05` + DAG head,438046465 tham số exact (427616513 +10429952), auditor compliant. Teacher Qwen3-VL-32B-Instruct @ `0cfaf48183f594c314753d30a4c4974bc75f3ccb`,33357390064 tham số, BF16, không quantize, chỉ xử lý train offline theo ADR0007.
- **Phần cứng:** NVIDIA RTX PRO6000 Blackwell Server Edition96GB. Python3.13.16, torch2.11.0+cu130, Transformers5.26.0, Accelerate1.16.0, NumPy2.2.6, Pillow11.3.0, huggingface-hub2.6.0. Internet OFF.
- **Model mode:** `valid_for_submission:false`, `fallback_mode:false`: experiment stage1/một reference, không có reranker hoặc submission. Không phải fallback.

## Lệnh tương đương

```text
python scripts/run_student_ablation.py --phase prepare --config configs/student_teacher_ablation.yaml
  --data-dir /kaggle/input/datasets/bonguynvnl/cirr-dataset/CIRR
  --backbone-path /kaggle/input/datasets/bonguynvnl/cirr-student-backbone/model
  --output-dir /kaggle/working/student_ablation_20261210_090055

python scripts/benchmark_cirr_teacher.py --config configs/student_teacher_labeling.yaml
  --profile rtx6000_32b_bf16 --data-dir /kaggle/input/datasets/bonguynvnl/cirr-dataset/CIRR
  --model-path /kaggle/input/datasets/bonguynvnl/cirr-teacher-qwen3vl32b/model
  --output-dir /kaggle/working/student_ablation_20261210_090055/teacher_training_labels
  --candidate-manifest /kaggle/working/student_ablation_20261210_090055/candidate_manifest.json
  --candidate-manifest-sha256 7214413803f29bb63e42cdb678512ddc705f39c7e3993b57ae44e6cdffd808e5
  --reservation configs/audits/cirr_train_group_audit_v1.json
  --reservation-sha256 88239cf079846e34fd8a30ddfceb3eab45c8255e39a701e90df2003def9f85c4

python scripts/run_student_ablation.py --phase train --config configs/student_teacher_ablation.yaml
  --data-dir /kaggle/input/datasets/bonguynvnl/cirr-dataset/CIRR
  --output-dir /kaggle/working/student_ablation_20261210_090055
  --teacher-output /kaggle/working/student_ablation_20261210_090055/teacher_training_labels
```

## Kết quả validation

Thang0..1. Hai nhánh student lấy trung bình3 seed; backbone-only không train.

| Nhánh | Overall_Score | Rsubset@1 |
| --- | ---: | ---: |
| BGE native, không train | **0,60033** | **0,74504** |
| Student original | 0,57996 | 0,67002 |
| Student + teacher | 0,58168 | 0,67376 |

| mAP | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE native | 0,42502 | 0,54185 | 0,55472 | 0,56035 | 0,56139 |
| Original, mean3 seeds | 0,40118 | 0,51844 | 0,53291 | 0,53880 | 0,54011 |
| Teacher, mean3 seeds | 0,40301 | 0,52061 | 0,53474 | 0,54066 | 0,54197 |

| Recall | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE native | 0,42502 | 0,73212 | 0,82707 | 0,91557 | 0,95145 |
| Original, mean3 seeds | 0,40118 | 0,71091 | 0,81815 | 0,90784 | 0,95288 |
| Teacher, mean3 seeds | 0,40301 | 0,71370 | 0,81823 | 0,90784 | 0,95320 |

| Seed | Original Overall | Teacher Overall | Delta, chưa làm tròn |
| --- | ---: | ---: | ---: |
| 42 | 0,57864 | 0,58074 | +0,00210081 |
| 43 | 0,58124 | 0,58387 | +0,00262949 |
| 44 | 0,58000 | 0,58042 | +0,00042113 |

Cả3 seed tăng, nhưng primary delta sau khi trung bình metric theo query qua seed chỉ **+0,00171814**, tương đương **+0,1718 điểm phần trăm**. Bootstrap2000 lần theo67 component, seed419: CI95% **[-0,00027597; +0,00375185]**, tức[-0,0276; +0,3752] điểm phần trăm, **còn chứa0**. Kết luận đã khóa `no_consistent_improvement_demonstrated` là đúng. CI chỉ resample nhóm val, không bao phủ mọi bất định theo seed. Hiệu Overall từ metric trung bình seed hơi khác hiệu hai mean Overall vì harmonic mean phi tuyến; không phải bug làm tròn.

Teacher student vẫn thấp hơn BGE native khoảng1,87 điểm phần trăm Overall; original thấp hơn khoảng2,04 điểm. Teacher không cứu được khoảng giảm này trong pilot. Không kết luận mọi cách dùng teacher đều vô ích; đây chỉ là cấu hình, loss và phần train đã đo. Không so trực tiếp với kết quả128-query/reranker của pipeline lab.

## Nhãn teacher và hiệu năng offline

| Chỉ số | Giá trị |
| --- | ---: |
| Candidate unjudged | 3072 trên1024 query |
| Positive được nhận | 1111 trên564 query |
| Negative / unknown | 1849 /112 |
| Lỗi JSON / lỗi label-status | 93 /18 |
| Unknown hợp lệ ngoài lỗi | 1 |
| Chạm trần512 token | 2, đều lỗi và giữ unknown |
| Retry / OOM | 0 /0 |
| Batch được chọn / số batch | 48 /64 |
| Thời gian inference teacher | 1601,831s (26 phút42s) |
| Throughput teacher | 1,918 cặp/s |
| Peak allocated / reserved teacher | 77,004 /91,385GiB |
| Chuẩn bị teacher / checksum weights / nạp model | 21,689 /199,946 /7,225s |
| Calibration / warmup teacher | 97,166 /25,565s |
| Encode BGE train / val | 13,428 /6,788s |

1111 positive được nhận đúng từ raw output qua parser, không phải nhãn semantic do người kiểm chứng.18 lỗi consistency gồm11 positive có check chưa thỏa và7 negative không có check violated. Hai cặp chạm trần token đều bị loại khỏi positive, không tăng budget sau khi xem output.1849 negative và112 unknown không được đưa thành nhãn negative mới.

Batch probe4/8/16/32/48 đều qua policy, chọn48 đúng giới hạn allocated≤86GiB và free-after≥6GiB tại calibration. Reserved91,385GiB là peak bộ nhớ allocator giữ lại trong inference, không đồng nghĩa allocated hoặc bộ nhớ tensor đang dùng vượt86GiB. Không OOM, không cần giảm/tăng batch từ kết quả này. Thời gian throughput cộng từng batch một lần, không cộng các row latency trùng nhau.

Hai nhánh mỗi seed có cùng init hash và176 optimizer steps (22 batch ×8 epoch), history đủ8 epoch. Peak allocated lúc train head khoảng0,474–0,479GiB, **không phải peak pipeline inference** vì BGE đã cache và teacher đã thoát. Không dùng các số train rất ngắn để so hiệu suất hai phương pháp: warm/cold kernel overhead khác nhau và chi phí sinh nhãn/cache tách riêng. Không có indexing benchmark, RAM đỉnh liên tục hoặc latency online trong lượt này.

## Kiểm chứng và thay đổi

CRC ZIP,14 source snapshot/current source, config/method/prompt, candidate manifest, metadata và byte ảnh train/val đều khớp. Dựng lại partition và từng candidate bằng guard hiện tại; selection SHA256 `8ec094404b0b569a7619987b38bafe6a906a16624e9935107b6d5d2630424953` khớp. Tính lại acceptance, token/error/batch accounting, toàn bộ metric mảng per-query của6 run và cluster bootstrap, kết quả khớp report. Six checkpoint được nạp bằng `weights_only=True`, tensor finite, key/shape/epoch/metadata đúng, mỗi cặp trained state khác nhau nhưng khởi tạo giống nhau.

Bằng chứng máy: `outputs/kaggle_student_ablation_review.json` và `outputs/kaggle_student_checkpoint_review.json`. Không thực thi source từ ZIP, không train lại hoặc chạy PinPoint. Feature arrays cố ý không có trong ZIP; chỉ có hash của chúng. Cache local khác byte với cache Kaggle nên không dùng thay thế để tuyên bố đã tái tạo rankings/feature tensors. Đây là kiểm artifact/source/dữ liệu và metric đã xuất, chưa phải rerun inference độc lập từ cache gốc.

**Không phát hiện lỗi triển khai cần sửa.** Giữ nguyên runtime, parser, notebook, config và các checkpoint kết quả. Chỉ ghi báo cáo/cập nhật hướng dẫn, không cần upload hoặc chạy lại cùng notebook. Không promote checkpoint DAG của lượt này để thay BGE native, không dùng1111 positive như nhãn sạch để tự động mở rộng toàn dataset. Nếu làm thí nghiệm mới, cần version protocol và khai báo rõ đây là CIRR val đã xem; không chọn lại epoch/seed/threshold để biến kết quả này thành thắng.
