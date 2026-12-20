# 19/12/2026 — Chấm PinPoint bằng LoRA V7 theo hai phần

- Codex khởi chạy trên tài khoản Bảo theo yêu cầu của nhóm. [Kaggle phiên 1 của phần 1](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v7-part-1/versions/1/log) đã được chấp nhận và ghi nhận `QUEUED` ở lần kiểm tra đầu. [Kaggle phiên 1 của phần 2](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v7-part-2/versions/1/log) cũng đã được chấp nhận và ghi nhận `QUEUED` ở lần kiểm tra đầu.
- Commit `e3045441f769404d3645cdde0120d1121dcbdf25`, cây Git có thay đổi. SHA-256 mã nhúng `d657644fdd8a3aa9edf1dcc62d0b26cd89d0e8bf6af871c9b0f47be918e939ef`, notebook phần 1 `be182b8ff34c9d6cf1bf2f18fa84dbd820bf05a3afa3d845b9c4bfca9518e046`.
- Dùng [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), adapter V7 `final` bước 936, SHA-256 `4a9a081a188106c62be09b986b1509162c00fb67ca12b9fac7f4cde0fb1a803f`. Checkpoint đã được ấn định trước khi đánh giá PinPoint. Cổng kiểm kê yêu cầu đúng 3.554.374.656 tham số và dừng khi có fallback.
- Dùng lại mirror PinPoint `059d6e4` và danh sách Stage 1 cùng điểm truy hồi của V5/V6, SHA-256 `2a8e49142b169f4f5701653bacc055c69d4946b7d6c42f8c1e4c8d4bfdca4e6c`. Mỗi câu giữ đúng 50 ứng viên. Chỉ chạy rerank và trộn điểm với trọng số 0,8. Tính metric từ ranking đã lưu theo [ADR 0016](../decisions/0016-pinpoint-evaluation.md).
- [Manifest phân hoạch](../../outputs/kaggle_pinpoint/cs419-pinpoint-lora-v7-partition.json) có SHA-256 `a0a071a77b902cb4b02bfb42a41195919fbd9dc8a24c49b7c27ccf5197c92596`. Seed `cs419-pinpoint-v7-2026-12-19`. Hai phần lần lượt có 3.818 và 3.817 câu. Phần 1 có 3.315 câu một ảnh và 503 câu hai ảnh. Phần 2 có 3.314 câu một ảnh và 503 câu hai ảnh. Giữ nguyên cụm paraphrase theo bộ ảnh tham chiếu. Bản phát hành này thiếu cột `category` và `domain`.
- Yêu cầu RTX PRO 6000 BF16, notebook riêng tư, Internet tắt, nhóm 4 câu, tối đa 32 cặp và 16.384 token mỗi lô. Dừng mềm ở 11.400 giây, timeout 12.600 giây. Trạng thái xuất `valid_for_submission: false` vì đây là đánh giá tập con trên Stage 1 đã lưu từ cây có thay đổi.

## Lệnh đã chạy

```powershell
python -X utf8 kaggle/build_pinpoint_v7.py
kaggle -W kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-lora-v7-part1 --accelerator NvidiaRtxPro6000 --timeout 12600
kaggle -W kernels status bonguynvnl/cs419-pinpoint-lora-v7-part-1
```

## Kết quả

Đã đối chiếu 7.635 ID và ảnh tham chiếu với Stage 1 và xác minh SHA-256 của adapter, tệp trạng thái, bộ dữ liệu và manifest phân hoạch. Hai bài kiểm thử PinPoint V6 đều đạt. Dựa trên độ trễ thực đo của V6, ước tính riêng rerank và trộn điểm phần 1 khoảng 1 giờ 36 phút. Chi phí tạo index thuộc lượt V5.

Hai phiên đều hoàn tất. Đã lưu [phần 1](../../outputs/kaggle_pinpoint/results/bao-v7-part-1/pinpoint_v7_part1/run.json) đủ 3.818 câu và [phần 2](../../outputs/kaggle_pinpoint/results/bao-v7-part-2/pinpoint_v7_part2/run.json) đủ 3.817 câu.

### Đối chiếu V5, V6 và V7 trên 3.817 câu của phần 2

- **Người chấm lại:** Codex. **Commit:** `e304544`, cây Git có thay đổi. **Phạm vi:** Xếp hạng sau trộn của ba checkpoint đã ấn định trên đúng phần 2 của manifest. Bước của V5, V6 và V7 lần lượt là 1.953, 2.814 và 936.
- **Lệnh:** Truyền đoạn Python qua stdin cho `& '.\.venv\Scripts\python.exe' -B -`. Đọc mảng `parts[1]`, dựng `RelevanceJudgment` từ Parquet theo quy ước ID và nhóm ảnh tham chiếu của `PinPointEvalDataset`, rồi gọi `evaluate_predictions(..., precision=6)` trên xếp hạng `image_ids` đã lưu trong Stage 2 của [V5](2026-12-18-pinpoint-lora-v5.md) và [V6](2026-12-19-pinpoint-lora-v6.md).
- **Xác minh:** Kiểm tra SHA-256 của manifest, Parquet và hai tệp Stage 2. Kiểm tra đủ 7.635 ID và cùng 50 ảnh mỗi câu cho V5/V6. Toàn bộ chỉ số tính lại trên 7.635 câu khớp hai tệp metric gốc trước khi lọc còn 3.817 ID.
- **Nguồn V7:** Log `Saved PinPoint` do người dùng cung cấp ghi `part: 2`, `count: 3817`, `planned: 3817`, `complete: true`. Đã đối chiếu với bản Stage 2 tải từ Kaggle. SHA-256 của Stage 2 khớp log và metadata, `613d4a24640644bac199806304b7ed25881116d396eac89f11f21c67dedc7555`.
- **Phần cứng:** AMD Ryzen 7 7435HS, Python với PyArrow 26.0.1 và NumPy 2.5.4. Chỉ đọc xếp hạng và chấm trên CPU. Đường suy luận, fallback và indexing thuộc các lần chạy nguồn. **Trạng thái xuất:** `valid_for_submission: false` vì đây là điểm trên tập con.

| Chỉ số | V5 | V6 | V7 |
| --- | ---: | ---: | ---: |
| Overall | 0,232622 | 0,231064 | 0,235493 |
| mAP@1 | 0,323291 | 0,326434 | 0,330364 |
| mAP@5 | 0,225074 | 0,222513 | 0,227612 |
| mAP@10 | 0,200256 | 0,197710 | 0,203061 |
| mAP@25 | 0,204986 | 0,202115 | 0,208051 |
| mAP@50 | 0,213765 | 0,211315 | 0,216373 |
| Recall@1 | 0,056579 | 0,056561 | 0,057980 |
| Recall@5 | 0,180087 | 0,175726 | 0,180222 |
| Recall@10 | 0,257551 | 0,254516 | 0,261973 |
| Recall@25 | 0,357591 | 0,353451 | 0,361426 |
| Recall@50 | 0,422694 | 0,422694 | 0,422694 |
| HitRate@1 | 0,32329 | 0,32643 | 0,33036 |
| HitRate@5 | 0,55253 | 0,54231 | 0,55017 |
| HitRate@10 | 0,63505 | 0,63270 | 0,64029 |
| HitRate@25 | 0,71522 | 0,71365 | 0,71627 |
| HitRate@50 | 0,75897 | 0,75897 | 0,75897 |
| mAP@10_no_hn | 0,20363 | 0,20061 | 0,20690 |
| Delta_mAP_pct | 1,684% | 1,468% | 1,889% |
| NegRecall@10 | 0,05539 | 0,05409 | 0,05644 |
| Ling_Sens | 0,22064 | 0,22594 | 0,22110 |

Overall của V7 cao hơn V5 0,2871 điểm phần trăm và cao hơn V6 0,4429 điểm phần trăm. V7 có mAP cao nhất ở cả năm ngưỡng và NegRecall@10 cao nhất. Recall@50 và HitRate@50 bằng nhau cho cả ba bản vì giữ cùng bộ 50 ứng viên mỗi câu.

### Đối chiếu V5, V6 và V7 trên 3.818 câu của phần 1

Chấm lại bằng cùng lệnh, phần cứng và tệp Stage 2 đã xác minh ở trên, lần này dùng `parts[0]` của manifest. Đối chiếu Stage 1 và Parquet xác nhận hai phần phủ đủ 7.635 ID.

| Chỉ số | V5 | V6 | V7 |
| --- | ---: | ---: | ---: |
| Overall | 0,221857 | 0,220161 | 0,224433 |
| mAP@10 | 0,194146 | 0,191251 | 0,197981 |
| Recall@10 | 0,244996 | 0,241018 | 0,248866 |

### Kết quả V7 trên đủ 7.635 câu

Codex tải hai output bằng `kaggle -W kernels output bonguynvnl/cs419-pinpoint-lora-v7-part-<n>/1 -p outputs/kaggle_pinpoint/results/bao-v7-part-<n> --page-size 100`. Hai lượt GPU dùng commit `e304544` với cây Git có thay đổi, cấu hình Shared Qwen đã nêu và cùng adapter bước 936. Cả hai qua kiểm kê 3.554.374.656 tham số, `fallback_mode: false`.

Dùng `& '.\.venv\Scripts\python.exe' -B -` trên AMD Ryzen 7 7435HS để đọc và xác minh hai tệp Stage 2 qua `read_progress`, so SHA-256 với metadata, kiểm tra đúng 50 ứng viên Stage 1 cho mỗi truy vấn, rồi ghép theo ID và chấm bằng `evaluate_predictions(..., precision=6)`. Cả hai kết quả chấm riêng đều khớp tệp metric trên Kaggle. Tập hợp ID bản gộp khớp đủ 7.635 nhãn Parquet và Stage 1. Đợt xác minh và chấm trên CPU mất 7,514 giây trước khi ghi gói ZIP. Lượt này đọc ranking đã lưu và giữ nguyên thứ tự ảnh.

- **Phần 1:** Stage 2 SHA-256 `abc22a395db8f3a995c93964b09387c75cce51b0474fac0ab52bce364d034581`. Tổng thời gian 5755,40 giây. Độ trễ rerank và trộn trung bình 1.500,483 ms, P95 2.110,997 ms. Peak RAM 3.685,46 MB, peak VRAM 9.768,22 MB.
- **Phần 2:** Stage 2 SHA-256 `613d4a24640644bac199806304b7ed25881116d396eac89f11f21c67dedc7555`. Tổng thời gian 5709,70 giây. Độ trễ rerank và trộn trung bình 1.491,030 ms, P95 2.104,191 ms. Peak RAM 3.588,92 MB, peak VRAM 9.853,06 MB.
- Hai phần chạy trên RTX PRO 6000 Blackwell Server Edition, BF16, 0 OOM. Chi phí tạo index thuộc lượt V5.
- **Bản gộp:** [ZIP gồm ranking và điểm](../../outputs/kaggle_pinpoint/results/bao-v7-merged-7635/pinpoint_v7_full_DO_NOT_SUBMIT.zip), [điểm JSON](../../outputs/kaggle_pinpoint/results/bao-v7-merged-7635/pinpoint_metrics.json), [Stage 2](../../outputs/kaggle_pinpoint/results/bao-v7-merged-7635/stage2.jsonl). SHA-256 Stage 2 gộp `4950199b10bafd03417e251143531117595c4478a7890c4fbac87440eaa607a1`. Cờ `valid_for_submission: false` do dùng bản Stage 1 đã đóng băng từ cây mã có thay đổi.

| Chỉ số | V5 | V6 | V7 |
| --- | ---: | ---: | ---: |
| Overall | 0,227240 | 0,225613 | 0,229964 |
| mAP@1 | 0,314473 | 0,316306 | 0,319712 |
| Recall@1 | 0,054890 | 0,054843 | 0,056409 |
| HitRate@1 | 0,31447 | 0,31631 | 0,31971 |
| mAP@5 | 0,220322 | 0,218177 | 0,223203 |
| Recall@5 | 0,175205 | 0,171365 | 0,175623 |
| HitRate@5 | 0,53189 | 0,52495 | 0,53058 |
| mAP@10 | 0,197201 | 0,194480 | 0,200521 |
| Recall@10 | 0,251272 | 0,247766 | 0,255419 |
| HitRate@10 | 0,60602 | 0,60210 | 0,60995 |
| mAP@25 | 0,202590 | 0,199640 | 0,205957 |
| Recall@25 | 0,347970 | 0,345022 | 0,351342 |
| HitRate@25 | 0,68003 | 0,67859 | 0,68251 |
| mAP@50 | 0,211112 | 0,208559 | 0,214069 |
| Recall@50 | 0,412605 | 0,412605 | 0,412605 |
| HitRate@50 | 0,72574 | 0,72574 | 0,72574 |
| mAP@10_no_hn | 0,20120 | 0,19836 | 0,20508 |
| Delta_mAP_pct | 2,026% | 1,995% | 2,271% |
| NegRecall@10 | 0,05445 | 0,05379 | 0,05542 |
| Ling_Sens | 0,21270 | 0,21723 | 0,21275 |

Overall V7 tăng 0,2724 điểm phần trăm so với V5 và 0,4351 điểm phần trăm so với V6 trên cùng 7.635 câu. V7 có mAP cao nhất ở cả năm ngưỡng. V6 có NegRecall@10 thấp nhất.
