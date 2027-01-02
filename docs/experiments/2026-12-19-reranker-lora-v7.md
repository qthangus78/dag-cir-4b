# 19–20/12/2026 — LoRA V7 và đối chứng Shared Qwen

**So với V5**, V7 có Overall sau trộn thấp hơn trên 4.181 câu CIRR val (0,749137 → 0,738139) và cao hơn trên 110 câu MERIT với gallery riêng (0,706628 → 0,731719). Chỉ 508 câu ngoài mẫu chọn có đủ điểm V5, V6 và V7.

[PinPoint V7](#pinpoint-v7) và [Stage 1 của lượt V5](#qwen-embedding-trên-pinpoint) chỉ dùng để báo cáo. Nhóm không dùng PinPoint để train hay chọn checkpoint.

## Huấn luyện V7

Theo [lịch lấy mẫu và trọng số V7](#thiết-kế-v7), nhóm tăng tỷ lệ câu nhiều đích, giảm trọng số nhãn chưa xác minh, loại 1.004 cặp âm CIRR, giữ 32 cặp ở trọng số 0,2 và đối chiếu 41 ánh xạ MERIT theo pixel.

- Shared Qwen, LoRA hạng 16, AdamW, seed 42, tốc độ học đỉnh 0,00005, khởi động 28 bước. Mỗi bước tối đa 16 truy vấn, mỗi lô nhỏ tối đa 32 cặp và 16.384 token.
- Chỉ đánh giá adapter cuối ở bước 936 sau 85.513 lượt cặp. RTX PRO 6000 Blackwell, BF16, 3.554.374.656 tham số, `fallback_mode: false`, `valid_for_submission: false` theo [ADR 0010](../decisions/0010-offline-label-distillation.md).
- Mã ban đầu ở `c85e9af`, kết quả cuối ở `e304544`, cả hai có thay đổi cục bộ. [Tổng kết](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/summary.json) · [Manifest](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/run_manifest.json)

## So sánh trên CIRR val

Cả ba bản dùng [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), cùng thứ tự 50 ứng viên Stage 1 và hệ số trộn 0,8. Bảng ghi Overall sau trộn. Loại 561 câu từng dùng chọn checkpoint còn 3.620 câu, gồm mẫu 508 câu.

| Phạm vi | V5 bước 1.953 | V6 bước 2.814 | V7 bước 936 |
| --- | ---: | ---: | ---: |
| Toàn bộ 4.181 câu | 0,749137 | — | 0,738139 |
| Ngoài mẫu chọn, 3.620 câu | 0,749092 | — | 0,738046 |
| Cùng 508 câu đã chấm đủ ba bản | 0,804227 | 0,808820 | 0,787354 |

V6 dẫn đầu trên 508 câu. [Kết quả V6](../../artifacts/kaggle/cir-reranker-lora/download-v6/output/cir_reranker/eval/held_2814.json) ghi 508/3.620 câu. Ngày 20/12, nhóm dùng lại 1.069 xếp hạng V6 (561 + 508) và gửi [phiên bổ sung](https://www.kaggle.com/code/bonguynvnl/cs419-cirr-val-lora-v5-v6-v7/versions/2/log) cho 3.112 câu còn thiếu. Dấu gạch ngang chỉ điểm chưa xác minh cục bộ.

## Kết quả V7 theo tập

| Tập | Overall Stage 1 | Overall rerank | Overall sau trộn |
| --- | ---: | ---: | ---: |
| CIRR val (4.181) | 0,653288 | 0,712643 | 0,738139 |
| CIRR ngoài nhóm chọn cũ (3.620) | 0,657751 | 0,710707 | 0,738046 |
| MERIT proxy (110) | 0,658593 | 0,720942 | 0,731719 |
| MERIT nhiều đích (46) | 0,583719 | 0,601113 | 0,629032 |
| MERIT nhiều đích có âm khó (31) | 0,591663 | 0,617743 | 0,631312 |

| Tập | mAP@10 sau trộn | Recall@10 sau trộn |
| --- | ---: | ---: |
| CIRR val (4.181) | 0,704617 | 0,916766 |
| CIRR ngoài mẫu chọn (3.620) | 0,704295 | 0,917956 |
| MERIT proxy (110) | 0,697591 | 0,883745 |

Trên 46 câu MERIT nhiều đích, mAP@10 khi chỉ rerank giảm từ 0,561499 ở V5 xuống 0,550811 ở V7. Sau trộn, V7 đạt 0,588381. Lập index ngoại tuyến cho 2.744 ảnh MERIT mất 54,03 giây. CIRR dùng lại Stage 1. Overall sau trộn đạt 0,846392 trên 120 câu FashionIQ và 0,859815 trên 30 câu M-FashionIQ.

[CIRR](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/eval/final.json) · [MERIT](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/eval/MERIT.json) · [FashionIQ](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/eval/FashionIQ.json) · [M-FashionIQ](../../artifacts/kaggle/cir-reranker-lora/download-v7-resume/quick-save-cirr-merit/cir_reranker/eval/M-FashionIQ.json)

### Lệnh huấn luyện và đối chiếu CIRR

Các script dựng V7 đã gỡ. Cấu hình `reranker_lora_v7.yaml` và `reranker_lora.yaml` nằm ở commit `10e99aa`. [Notebook huấn luyện](../../artifacts/kaggle/cir-reranker-lora/run-v7/cir-reranker-lora.ipynb)

```powershell
python -X utf8 -u kaggle/pack_reranker_lora_v7.py
python -X utf8 kaggle/build_reranker_lora_v7.py
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run-v7 --accelerator NvidiaRtxPro6000 --timeout 21600
```

Đối chiếu CIRR tại `f240809` có thay đổi cục bộ. [Manifest đầu vào](../../outputs/kaggle_cirr_val/plan.json)

```powershell
python -B outputs/kaggle_cirr_val/build.py
kaggle -W datasets create -p (Resolve-Path 'outputs/kaggle_cirr_val/delta').Path --keep-tabular
kaggle -W kernels push -p (Resolve-Path 'outputs/kaggle_cirr_val/notebook').Path --accelerator NvidiaRtxPro6000 --timeout 12600
```

## PinPoint V7

Ngày 19/12, V7 đạt **Overall 0,229964** trên 7.635 câu. Adapter bước 936 đã khóa trước khi đánh giá. Bản nghiên cứu dùng Stage 1 lưu từ cây mã có thay đổi, `valid_for_submission: false`.

- Shared Qwen tại `e304544` có thay đổi cục bộ, 3.554.374.656 tham số, `fallback_mode: false`.
- PinPoint `059d6e4` dùng lại 50 ứng viên và điểm Stage 1 của V5/V6. Chỉ rerank và trộn với trọng số 0,8. Chi phí index thuộc lượt V5.
- [Manifest](../../outputs/kaggle_pinpoint/cs419-pinpoint-lora-v7-partition.json) giữ các câu diễn đạt lại của cùng nhóm ảnh tham chiếu trong một phần. Hai notebook chạy RTX PRO 6000 BF16, tắt Internet, nhóm 4 truy vấn, tối đa 32 cặp và 16.384 token mỗi lô.

| Phiên Kaggle | Truy vấn | Rerank và trộn trung bình | P95 | RAM đỉnh | VRAM đỉnh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Phần 1](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v7-part-1/versions/1/log) | 3.818 | 1.500,483 ms | 2.110,997 ms | 3.685,46 MB | 9.768,22 MB |
| [Phần 2](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v7-part-2/versions/1/log) | 3.817 | 1.491,030 ms | 2.104,191 ms | 3.588,92 MB | 9.853,06 MB |

### Kết quả V7 trên đủ 7.635 câu

Kiểm tra SHA-256 và 50 ứng viên mỗi câu, ghép theo ID rồi chấm toàn tập bằng `evaluate_predictions(..., precision=6)` theo [ADR 0018](../decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint). Điểm CPU từng phần khớp Kaggle.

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

Overall V7 cao hơn V5 0,2724 điểm phần trăm và V6 0,4351 điểm phần trăm. V7 có mAP cao nhất ở cả năm ngưỡng. V6 có NegRecall@10 thấp nhất.

### Tái lập PinPoint V7

Script dựng notebook đã gỡ. Mã chạy nằm trong `outputs/kaggle_pinpoint/cs419-pinpoint-lora-v7-part1/` và `cs419-pinpoint-lora-v7-part2/`. Lệnh lịch sử cho phần 1 bên dưới dùng cùng cấu hình với phần 2.

```powershell
python -X utf8 kaggle/build_pinpoint_v7.py
kaggle -W kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-lora-v7-part1 --accelerator NvidiaRtxPro6000 --timeout 12600
```

[Điểm JSON](../../outputs/kaggle_pinpoint/results/bao-v7-merged-7635/pinpoint_metrics.json) · [Xếp hạng gộp](../../outputs/kaggle_pinpoint/results/bao-v7-merged-7635/stage2.jsonl.gz) · [Gói nghiên cứu](../../outputs/kaggle_pinpoint/results/bao-v7-merged-7635/pinpoint_v7_full_DO_NOT_SUBMIT.zip)

SHA-256 của Stage 2 gộp sau khi giải nén là `4950199b10bafd03417e251143531117595c4478a7890c4fbac87440eaa607a1`.

## Qwen embedding trên PinPoint

Ngày 20/12, Bảo chấm lại `candidate_ids` của [lượt V5](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v5-resume) trước rerank và trộn điểm. **Overall CS419 đạt 0.211514.** Recall@50 đạt 0.454152 với một ảnh tham chiếu và 0.138835 với hai ảnh.

- [Notebook CPU riêng tư phiên 2](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-qwen-embedding-score/versions/2) tại `f240809`, nguồn V5 tại `c85e9af`, cả hai có thay đổi. SHA-256 notebook `a1386fbd226ad3a729781995e772992066cc27e5e1d732e11f4792ab5cbdf0f4`, Stage 1 `2a8e49142b169f4f5701653bacc055c69d4946b7d6c42f8c1e4c8d4bfdca4e6c`.
- Stage 1 theo [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), Qwen3-VL-Embedding-2B revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`, 2.127.532.032 tham số, BF16, 2.048 chiều, FAISS FlatIP, DAG head tắt. Nguồn ghi `fallback_mode: false`.
- PinPoint `059d6e4`, đủ 7.635 truy vấn và 50 ứng viên duy nhất mỗi câu. Index nguồn có 109.598/109.600 ảnh do hai ảnh CDN lỗi HTTP 403.
- Chỉ xuất bảng điểm nghiên cứu, `valid_for_submission: false`. CPU cục bộ cho cùng toàn bộ chỉ số.

mAP có trọng số đạt 0.217126049 và Recall có trọng số đạt 0.206184732. [Bảng điểm JSON](../../outputs/kaggle_pinpoint/results/bao-qwen-embedding-score/pinpoint_qwen_embedding_metrics.json), SHA-256 `77c898b7283ff2da736e3096434e7119f944ae0f0c8152de327aa51cc6b0b71a`.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0.283955 | 0.197934 | 0.177509 | 0.184482 | 0.194523 |
| Recall | 0.048227 | 0.160792 | 0.235216 | 0.337495 | 0.412605 |
| HitRate | 0.283960 | 0.497710 | 0.573670 | 0.668630 | 0.725740 |

mAP@10 sau khi bỏ ảnh âm khó đạt 0.18875, tăng tương đối 6.33%. NegRecall@10 đạt 0.08942. Ling. Sens. đạt 0.18609.

| Ảnh tham chiếu | Số truy vấn | Overall | mAP@10 | Recall@10 | Recall@50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 6629 | 0.234481 | 0.197748 | 0.261081 | 0.454152 |
| 2 | 1006 | 0.060002 | 0.044140 | 0.064781 | 0.138835 |

Lượt CPU dùng 103.419 giây để đọc, xác minh đầu vào và tính điểm. Lượt GPU nguồn lập chỉ mục ngoại tuyến trong 1.080,445 giây, mã hóa truy vấn trong 91,745 giây và tìm kiếm trong 208,069 giây.

### Lệnh chấm Stage 1 trên CPU

```powershell
kaggle -W kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-qwen-embedding-score --timeout 900
kaggle -W kernels status bonguynvnl/cs419-pinpoint-qwen-embedding-score
kaggle -W kernels output bonguynvnl/cs419-pinpoint-qwen-embedding-score/2 -p outputs/kaggle_pinpoint/results/bao-qwen-embedding-score --page-size 50
```

## Thiết kế V7

Phần này ghi cách lập lịch trước phiên GPU ngày 19/12. Kết quả thực tế nằm ở [phần huấn luyện](#huấn-luyện-v7). V7 thay đổi cả cách lấy mẫu và trọng số nhãn nên không thể tách tác dụng của từng thay đổi.

### Cơ sở chọn mẫu

Đối chiếu V5 và V6 cho thấy V6 ở bước 2.814 đã xử lý 223.454 lượt cặp, trong đó 161.840 cặp phân biệt. So với V5 chỉ có thêm 6.557 cặp dương và 537 cặp âm khó, không có âm CIRR mới. Khối thứ tư diễn ra sau checkpoint đã chọn. Trên 508 câu đầu ngoài tập chọn, V6 hơn V5 0,46 điểm phần trăm Overall, khoảng bootstrap 95% từ −0,44 đến +1,39. Chưa thể quy thay đổi cho sampling hay loss riêng lẻ.

- Nếu đọc mỗi query một lần với trọng số bằng nhau, CIRR chiếm 90,33% và chỉ 10,41% query có nhiều đích. Trong 26.770 câu CIRR một đích, phần lớn chưa được teacher chấm. [Teacher chỉ chấm 2.280 câu CIRR train](../research/external-cir-import.md). Số dương trong manifest phản ánh cả độ phủ gán nhãn.
- Nếu bỏ toàn bộ CIRR một đích, còn 4.475 query, tỷ lệ nhiều đích lên 72,72%. Đổi lại, mất 106.212 so sánh dương–âm sau lọc. Trong 14.286 cặp dương còn lại có 7.891 cặp bổ sung ngoài nhãn gốc. Giữ một phần CIRR một đích để bảo toàn tín hiệu phân biệt ảnh gần giống nhau.
- MERIT cung cấp 1.847 câu hai ảnh tham chiếu. Trong 1.182 query có nhiều đích **theo nhãn gốc** của cả bộ, 1.123 đến từ MERIT và 59 từ CIRCO. Cả 1.455 câu CIRR nhiều đích đều dựa vào nhãn bổ sung. Vì vậy cần đo riêng khả năng xếp nhiều đích trên MERIT.

### Khóa dữ liệu và kiểm tra nguồn nhãn

Dùng [manifest train](../../data/cirr_distill/queries_train.json) cùng [corpus](../../data/cirr_distill/corpus_train.json) và [caption CIRR train](../../data/CIRR/captions/cap.rc2.train.json). Không ghi đè manifest, lịch ba tệp hay gói Kaggle của V5/V6.

| Đầu vào | SHA-256 |
| --- | --- |
| `queries_train.json` | `da6c26333869b5f851e9ceb67a44a205eeb4aa7f685c168465605d14ba2a7730` |
| `cap.rc2.train.json` | `ca21ead38fb9487e432cb01339e5bc1a0693a982daff52197eab8e517e8c8a36` |

1. Gọi `DatasetSplitGuard.assert_trainable` trước khi đọc từng nguồn train và `assert_no_eval_overlap` sau khi nạp corpus, ID và đường dẫn tham chiếu như [loader hiện có](../../kaggle/lora_data.py). Chỉ nhận `train_eligible=true`. Kiểm tra thứ tự hai ảnh MERIT, ID trùng, xung đột dương–âm, ảnh tham chiếu lọt vào ứng viên và đường dẫn thiếu.
2. Nối CIRR theo `str(pairid) == query_id`. Kiểm tra khớp ảnh tham chiếu và `target_hard`. Từ 112.524 âm trong nhóm, bỏ khỏi cả BCE và ranking **1.004 cặp** có `target_soft >= 0.5` gồm 412 cặp mức 1,0 và 592 cặp mức 0,5, theo [loader CIRR gốc](../../src/data/cirr_dataset.py#L119). Không chuyển các ảnh này thành dương. Giữ 32 cặp mức 0,2 theo quy tắc hiện hành, ghi riêng để rà. Lọc trong bản dùng train V7.
3. Packer cũ chỉ đóng gói caption CIRR val. Tạo trên CPU tệp phụ gồm ID query, ID ảnh và mức soft của các cặp bị loại, kèm hash hai đầu vào, hash tệp phụ và phiên bản quy tắc. Đưa vào gói V7 và kiểm lại hash, số cặp cùng các phép giao trên Kaggle. Dừng nếu thiếu tệp hoặc lệch số liệu.
4. MERIT dùng `gallery_positive_ids` và `gallery_hard_negative_ids` từ ba nguồn `merit`, `merit_shoes`, `merit_multi` sau khi chuẩn hóa ID. Khi đối chiếu 1.847 câu, 19 đích gốc và 22 âm khác ID sau gộp giữa các nguồn. Đã xác nhận tất cả khớp theo kích thước và SHA-256 pixel RGB sau chỉnh hướng EXIF. Bảo toàn bảng ánh xạ này khi đóng gói.
5. Đếm theo cặp `(query_id, image_id)`. Đích trong `target_hard` luôn được ưu tiên khi trùng nhãn teacher. Trên toàn bộ train có 33.165 dương gốc, 7.667 dương thêm từ Qwen 32B, 224 dương tạm thời của LaSCo và 119.780 âm sau lọc. Không coi ảnh chưa chấm là âm.

### Lịch lấy mẫu V7

| Nguồn | Query mỗi vòng | Tỷ trọng | Query nhiều đích | Cặp dương | Cặp âm sau lọc |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIRR một đích luân phiên | 3.000 | 40,13% | 0 | 3.000 | 11.904 / 11.901 |
| CIRR nhiều đích | 1.455 | 19,46% | 1.455 | 7.144 | 5.308 |
| MERIT | 1.847 | 24,71% | 1.184 | 3.672 | 5.730 |
| FashionIQ | 500 | 6,69% | 388 | 2.172 | 0 |
| M-FashionIQ | 500 | 6,69% | 92 | 681 | 2.000 |
| LaSCo | 104 | 1,39% | 76 | 328 | 314 |
| CIRCO | 69 | 0,92% | 59 | 289 | 216 |
| **Tổng** | **7.475** | **100%** | **3.254** | **17.286** | **25.472 / 25.469** |

Dấu gạch chéo phân cách vòng 1 và vòng 2. Mỗi vòng có **43,53% query nhiều đích**, **40,40% ngoài CIRR** và **24,71% hai ảnh tham chiếu**. Có 6.853 query có âm, 622 query chỉ tính BCE dương, trong đó có toàn bộ 500 query FashionIQ. Có 2.845 query vừa nhiều đích vừa có âm.

#### Tái lập thứ tự

Dùng Python 3.13, `rows` là các bản ghi sau lọc. Chia theo số `positive_ids` phân biệt. Sắp ID dạng chuỗi theo thứ tự từ điển trước khi xáo trộn. Không lấy lượt từ `epoch_*.jsonl` của V6.

```python
import hashlib
import random

single = sorted(r["query_id"] for r in rows
                if r["source"] == "CIRR" and len(r["positive_ids"]) == 1)
core = sorted(r["query_id"] for r in rows
              if r["source"] != "CIRR" or len(r["positive_ids"]) > 1)
random.Random(42).shuffle(single)
for i in range(2):
    ids = core + single[3000*i:3000*(i+1)]
    random.Random(43+i).shuffle(ids)
    digest = hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()
    print(i + 1, len(ids), digest)
```

| Vòng | Lượt cặp | So sánh dương–âm | Bước cuối | SHA-256 thứ tự query |
| --- | ---: | ---: | ---: | --- |
| 1 | 42.758 | 53.402 | 468 | `4330d93440763806811ebc515af3d1c6b5553a8adab099b737398bc3f9c4122f` |
| 2 | 42.755 | 53.399 | 936 | `e04f45b2d08e56b312206daf051287afa5bcf0edb187a87f0d27182de50f2e3d` |

Hai vòng có 14.950 lượt, 10.475 truy vấn phân biệt, 85.513 lượt cặp và **57.659 cặp phân biệt**. Giữ nguyên 4.475 truy vấn ở cả hai vòng khiến 27.854 lượt cặp lặp lại (32,6%). Nhóm giới hạn ở hai vòng và giữ trọng số nguồn bằng 1.

### Loss và trọng số nhãn

**Mỗi query V7 có trọng số nguồn bằng 1.** Sampling đã tăng tỷ trọng MERIT. Trọng số bên dưới quyết định ảnh nào trong một query đóng góp nhiều vào gradient. Không yêu cầu mô hình xếp các ảnh dương theo độ tin cậy của nhãn.

#### Dương

Với một query, chia tập dương thành $G$ là đích gốc và $T$ là các đích bổ sung sau khi trừ $G$. Mọi query hiện có ít nhất một đích gốc. Chia đều trọng số trong mỗi nhóm. Nếu $T$ rỗng thì $G$ nhận 100%. Nếu có nhãn bổ sung, dùng tỷ lệ sau.

| Nguồn của $T$ | Tổng trọng số $G$ | Tổng trọng số $T$ |
| --- | ---: | ---: |
| Qwen 32B bổ sung | 0,60 | 0,40 |
| LaSCo tạm thời | 0,70 | 0,30 |

Gọi trọng số từng ảnh là $u_p$, tổng bằng 1. Ví dụ một GT và tám dương Qwen nhận lần lượt 0,60 và 0,05 mỗi ảnh. Không chia đều cả chín ảnh vì khi đó nhãn bổ sung chiếm 8/9 phần loss dương. Một query MERIT có ba GT và không có teacher nhận 1/3 mỗi GT. Dừng kiểm tra dữ liệu nếu một nhãn bổ sung không xác định được nguồn hoặc cả hai loại bổ sung cùng xuất hiện trong một query, vì lịch hiện tại không có trường hợp đó.

#### Âm

| Nguồn | Hệ số $v_n$ | Lý do |
| --- | ---: | --- |
| CIRR sau lọc, MERIT đã đối chiếu | 1,0 | Mức tham chiếu cho âm trong nhóm hoặc nhãn phát hành |
| M-FashionIQ | 0,2 | Top 4 của retriever, chưa xác minh từng cặp |
| CIRCO, LaSCo | 0,3 | Phán quyết tạm thời theo manifest |
| Ảnh mơ hồ bị loại, ảnh chưa gán nhãn | Bỏ khỏi tập $N$ | Không cho vào tử số hoặc mẫu số |

Các hệ số này là giả thuyết về mức tin cậy. Ví dụ, một query M-FashionIQ gồm bốn âm cùng hệ số 0,2 phải đóng góp 20% loss âm và ranking so với cùng bốn âm hệ số 1. Chia cho tổng hệ số sẽ làm mất tác dụng này.

#### Công thức cho một bước optimizer

Đặt $s$ là logit yes trừ no trước sigmoid, $b$ là số query thực trong **cả bước**, $a=7475/6853$ bù tỷ lệ query có âm. Dùng BCEWithLogits và softplus ở FP32.

$$
P_q=\sum_{p\in G\cup T}u_p\,\mathrm{BCE}(s_p,1),\qquad
N_q=\frac{1}{|N|}\sum_{n\in N}v_n\,\mathrm{BCE}(s_n,0)
$$

$$
R_q=\frac{1}{|N|}\sum_{p\in G\cup T}\sum_{n\in N}
u_p v_n\,\mathrm{softplus}(s_n-s_p)
$$

$$
L=\frac{1}{b}\sum_q\left[\tfrac12(P_q+aN_q)+0.3\,aR_q\right].
$$

Khi không có âm, đặt $N_q=R_q=0$ trước khi chia. Giữ hệ số ranking 0,3 của V6 để hạn chế số thay đổi. Không chuẩn hóa lại theo tổng độ tin cậy âm. Ghi riêng BCE dương, BCE âm, ranking và tỷ lệ đảo thứ tự theo nguồn. Theo dõi Brier, ECE và phân bố điểm trên phần có nhãn vì giảm trọng số âm có thể làm điểm yes tăng.

### Cấu hình dự kiến

Dùng [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml) và cấu hình nền `reranker_lora.yaml` tại commit `10e99aa`. Có 853 truy vấn mỗi vòng vượt 8 ứng viên, tối đa 16. Khi thiếu bộ nhớ, chia lô theo truy vấn và giữ đủ cặp so sánh.

| Hạng mục | V7 dự kiến |
| --- | --- |
| Khởi tạo | Qwen3-VL-Reranker-2B gốc, adapter và AdamW mới, seed 42. Đóng băng retriever, vision, merger, embedding và trọng số nền |
| LoRA | Rank 16, alpha 32, dropout 0,05 trên 7 projection decoder như V6. Dự kiến 17.432.576 tham số học, 3.554.374.656 tổng |
| Optimizer | AdamW, LR đỉnh 5e-5, warmup 28 bước rồi cosine về 0 tại 936, decay 0,01, clip 1,0, BF16 native |
| Bước cập nhật | Mỗi vòng 466 nhóm 16 query rồi hai nhóm 9 và 10. Gắn ID lượt theo vòng và query |
| Microbatch | Giới hạn cố định 16.384 token và 32 cặp. Giữ trọn một query, chia theo độ dài đã đo, tích lũy gradient theo mẫu số của cả bước |
| Đánh giá | 4 query mỗi nhóm, top 50 cố định, cùng processor và instruction, fusion 0,8, giữ nguyên phạt ảnh sao chép |
| Lưu | Chỉ xuất adapter tại bước 936. Lưu trạng thái khôi phục mỗi 200 bước và cuối mỗi vòng, kèm optimizer, scheduler, RNG, vị trí lấy mẫu, hash mã và dữ liệu |

**Phạm vi nghiên cứu.** Giữ `valid_for_submission: false` cho lượt có nhãn bổ sung theo [ADR 0010](../decisions/0010-offline-label-distillation.md). Không dùng truy vấn, ảnh, nhãn hoặc điểm PinPoint để lập lịch, train, chọn phương pháp, checkpoint hay trọng số. Việc đánh giá riêng sau khi khóa phương pháp tuân theo [ADR 0018](../decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint).
