# 24–26/12/2026 — LoRA V10 trên Shared Qwen và phân tích các bản trước

**V10 đạt Overall 0,548428 trên Visual 1.212** với 50 ứng viên và **0,248496 trên 7.635 câu PinPoint** với 100 ứng viên. Visual dùng để chọn adapter, PinPoint chỉ để báo cáo. [Phân tích V5 đến CORE](#chẩn-đoán-v5-đến-core) cho thấy ở V9-C, KD chỉ chiếm 0,9% giá trị loss. V10 chuyển sang học thứ tự 20 ảnh do Qwen 8B chấm.

## Huấn luyện

Theo [ADR 0023](../decisions/0023-reranker-lora-v10.md), nhóm khởi tạo adapter hạng 32 trên `Qwen/Qwen3-VL-Reranker-2B` gốc. BGE-VL-MLLM-S1 chọn 20 ảnh và Qwen3-VL-Reranker-8B chấm ngoại tuyến. V10 dùng cả MERIT và những danh sách có điểm teacher thấp. Hàm mất mát gồm KL trên danh sách ở nhiệt độ 1 và 0,25 × BCE trên nhãn.

- Một epoch gồm 5.930 truy vấn, 136.136 lượt chấm ảnh, 371 bước. Nhóm giữ riêng 100 truy vấn để đo KL với teacher. KL giảm từ 0,2569 xuống 0,1149 ở giữa epoch và còn 0,1090 khi kết thúc.
- Cấu hình [LoRA V10](../../configs/reranker_lora_v10.yaml) và [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml) tại commit `79ea9b6` có thay đổi cục bộ. RTX PRO 6000 Blackwell, BF16, 3.571.807.232 tham số, `fallback_mode: false`. Huấn luyện mất 7.860 giây, VRAM đỉnh 72 GB, không hết bộ nhớ.
- [Notebook phiên 2](https://www.kaggle.com/code/thngtrnnhquc/cir-reranker-lora-v10/versions/2/log) · [Tổng kết](../../artifacts/kaggle/cir-reranker-lora/download-v10/cir_reranker_v10/summary.json). SHA-256 của adapter dùng cho cả hai tập là `6bec8e19383343c9a23123bcd14d9d51c497c9f251e45bce6002dfd0b5eddeea`.

```powershell
.\.venv\Scripts\python.exe -B kaggle/build_reranker_lora_v10.py --preflight
.\.venv\Scripts\python.exe -B kaggle/build_reranker_lora_v10.py
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run-v10 --timeout 25200 --accelerator NvidiaRtxPro6000
```

## Đánh giá trên Visual 1.212

Nhóm dùng danh sách 50 ứng viên đã khóa (`33596ba8…`), không dựng lại index. Đây là lượt đánh giá trên validation, `valid_for_submission: false`. [Điểm sau trộn](../../artifacts/kaggle/cir-reranker-lora/download-v10/cir_reranker_v10/eval/visual_1212_epoch_1.json) của V10 gồm mAP@10 0,512980 và Recall@10 0,702193.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,4967 | 0,4912 | 0,5130 | 0,5282 | 0,5307 |
| Recall | 0,3097 | 0,5873 | 0,7022 | 0,7948 | 0,8326 |

Khoảng tin cậy 95% của chênh lệch Overall dùng 4.000 lần bootstrap ghép cặp theo truy vấn.

| Overall sau fusion | V10 | CORE epoch 2 | Chênh lệch | Khoảng tin cậy 95% |
| :--- | ---: | ---: | ---: | :--- |
| **Cả 1.212** | 0,548428 | **0,548959** | −0,0005 | [−0,0101; +0,0090] |
| CIRR (700) | 0,503723 | 0,509319 | −0,0056 | [−0,0186; +0,0071] |
| i-CIR (152) | 0,689147 | 0,724797 | −0,0356 | [−0,0703; −0,0020] |
| FashionIQ (120) | 0,561624 | 0,539988 | +0,0216 | [−0,0002; +0,0456] |
| MERIT (110) | 0,462375 | 0,439383 | +0,0230 | [−0,0179; +0,0630] |
| CIRCO (60) | 0,842785 | 0,812333 | +0,0305 | [+0,0128; +0,0522] |
| LaSCo (40) | 0,418701 | 0,383482 | +0,0352 | [−0,0141; +0,0855] |
| M-FashionIQ (30) | 0,584904 | 0,577927 | +0,0070 | [−0,0121; +0,0283] |

Trước khi trộn, Overall của V10 là 0,5525 và CORE là 0,5304. Sau trộn, CORE tăng điểm, còn V10 giảm, rõ nhất trên i-CIR (0,7203 xuống 0,6891). Rerank và trộn V10 theo lô 4 mất trung bình 1.444,58 ms/truy vấn, P95 là 2.492,62 ms, RAM đỉnh 8.216 MB và VRAM đỉnh 10.280 MB.

### Ghép V10 và V9-C

Nhóm tính lại trên CPU bằng cách lấy trung bình `p_yes` của hai adapter rồi trộn với điểm Stage 1 (α = 0,8). Nhóm đề xuất và đo cách ghép trên cùng tập Visual sau khi xem kết quả từng adapter, nên mức tăng có thể lạc quan.

| Cách xếp hạng | Overall | So với CORE epoch 2 | Khoảng tin cậy 95% | Tổng tham số |
| :--- | ---: | ---: | :--- | ---: |
| V9-C epoch 2 | 0,547485 | −0,0015 | — | 3.571.807.232 |
| V10 | 0,548428 | −0,0005 | [−0,0101; +0,0090] | 3.571.807.232 |
| **V10 + V9-C** | **0,564861** | **+0,0159** | [+0,0090; +0,0231] | 3.606.672.384 |
| V10 + CORE epoch 2 | 0,564512 | +0,0156 | [+0,0092; +0,0223] | 5.016.082.432, **vượt trần 4B** |
| CORE epoch 2 + V9-C epoch 2 | 0,5497 | +0,0007 | — | vượt trần 4B |

V10 và V9-C dùng chung mô hình nền. Các phương án ghép với CORE phải nạp thêm decoder, vượt giới hạn 4B.

### Phân tích theo số ảnh đúng

Sau khi có điểm mẫu PinPoint, nhóm phân tích lại **trên Visual** theo số ảnh đúng. Khoảng tin cậy dùng 4.000 lần bootstrap theo nhóm ảnh tham chiếu. Lợi ích của việc ghép V9-C tập trung ở các câu có 1–3 ảnh đúng.

| Số ảnh đúng | Số câu | CORE | V9-C | V10 | V10 + V9-C | V10 trừ CORE |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 599 | 0,5756 | 0,5703 | 0,5686 | 0,5891 | −0,0070 [−0,0225; +0,0089] |
| 2–3 | 373 | 0,5187 | 0,5245 | 0,5097 | 0,5330 | −0,0090 [−0,0249; +0,0067] |
| **Từ 4 trở lên** | 240 | 0,5226 | 0,5189 | **0,5477** | 0,5452 | **+0,0250** [+0,0120; +0,0386] |
| Riêng từ 7 trở lên | 67 | 0,5613 | 0,5531 | 0,5663 | 0,5702 | +0,0050 [−0,0146; +0,0251] |
| Từ 4 trở lên, chỉ CIRR | 71 | 0,3284 | 0,3242 | 0,3591 | 0,3510 | +0,0307 [+0,0011; +0,0611] |
| Từ 4 trở lên, chỉ i-CIR và CIRCO | 88 | 0,6589 | 0,6491 | 0,6883 | 0,6912 | +0,0295 [+0,0047; +0,0527] |

### Quyết định chọn adapter

[Quy tắc ban đầu](../../artifacts/kaggle/cir-reranker-lora/download-v10/cir_reranker_v10/eval/selection.json) chọn CORE theo Overall của cả 1.212 câu. [ADR 0024](../decisions/0024-choose-lora-v10.md) ghi quyết định sau đó chọn V10 chạy một lượt. Trên 512 câu ngoài CIRR, V10 đạt 0,6045 và CORE đạt 0,5977. Khoảng tin cậy 95% của chênh lệch là [−0,0077 đến +0,0213]. Bản ghép cần hai lượt rerank. Nhóm đã thấy điểm mẫu PinPoint khi thay đổi tiêu chí. ADR ghi điểm đó chỉ dùng để báo cáo.

### Đối chiếu đường chạy chính thức

Reranker trong `src/` nạp V10 theo [shared_qwen_lora_v10.yaml](../../configs/shared_qwen_lora_v10.yaml), chấm lại ba truy vấn của Visual 1.212 rồi so với `p_yes` mà notebook train đã lưu. Mỗi truy vấn có 50 ứng viên. Ngưỡng đạt đặt trước là sai lệch trung bình dưới 0,01.

| Truy vấn | Ảnh tham chiếu | Sai lệch trung bình | Sai lệch lớn nhất | Tương quan | Trùng top 10 | Cùng hạng 1 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `icir:antique_wooden_secretary_desk:1:1` | 1 | 0,0088 | 0,0401 | 0,9990 | 9/10 | Có |
| `37337` (CIRR) | 1 | 0,0063 | 0,0218 | 0,9990 | 10/10 | Có |
| `merit:train:125` | 2 | 0,0082 | 0,0245 | 0,9977 | 9/10 | Có |

- **Đạt.** Reranker gốc lệch trung bình 0,0834 trên 10 ứng viên đầu của truy vấn i-CIR, nên phép so phân biệt được có và không có adapter.
- Đo trên GPU laptop 6 GB với BF16 và batch 1. Bảng embedding của token nằm trên CPU để vừa VRAM. Điểm không trùng từng số với bản chạy trên RTX PRO 6000, và chưa tách được phần lệch do phần cứng với phần lệch do batch.
- Phép đo này chỉ gồm Stage 2. Lượt chạy hai tầng bằng lệnh chính thức chưa được thử vì hai model không vừa GPU này.

## Đánh giá trên toàn bộ PinPoint

Ngày 26/12, hai notebook chạy song song trên RTX PRO 6000 Blackwell, BF16, tắt Internet. Nhóm dùng [cấu hình 100 ứng viên](../../configs/shared_qwen_lora_v10_d100.yaml) ở commit `6c6b052` có thay đổi cục bộ. [ADR 0026](../decisions/0026-rerank-100-candidates.md) ghi phép so độ sâu trên Visual trước lượt chạy này. Theo [ADR 0018](../decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint), điểm PinPoint chỉ dùng để báo cáo.

Bản PinPoint `059d6e4` có 7.635 truy vấn và 109.600 ID ảnh. Index gồm 109.598 ảnh vì thiếu hai tệp. Reranker chấm 100 ứng viên rồi xuất 50 ảnh cho mỗi truy vấn. Nhóm tính lại hàng 50 ứng viên trên CPU từ `p_yes` của cùng lượt chạy.

| Cách xếp hạng, cùng lượt chạy | Overall | mAP@10 | Recall@10 | Recall@50 |
| :--- | ---: | ---: | ---: | ---: |
| Stage 1 | 0,211691 | 0,177567 | 0,235553 | 0,412853 |
| V10, 50 ứng viên, sau trộn (tính lại) | 0,242543 | 0,218960 | 0,276053 | 0,412853 |
| V10, 100 ứng viên, chỉ reranker | 0,2464 | 0,2194 | 0,2743 | 0,4413 |
| **V10, 100 ứng viên, sau trộn** | **0,248496** | 0,221865 | 0,279961 | 0,446194 |

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,3302 | 0,2433 | 0,2219 | 0,2285 | 0,2377 |
| Recall | 0,0593 | 0,1920 | 0,2800 | 0,3814 | 0,4462 |

Bảng trên ghi mAP và Recall của V10 sau trộn với 100 ứng viên. NegRecall@10 là 0,0832, so với 0,0894 ở Stage 1. Ở 2.930 truy vấn, Stage 1 xếp ít nhất một ảnh đúng ở vị trí 51–100. Recall của danh sách ứng viên tăng từ 0,4129 lên 0,4857 trước rerank.

### So sánh 50 và 100 ứng viên

Điểm Overall và khoảng tin cậy 95% dưới đây dùng 10.000 lần bootstrap theo nhóm ảnh tham chiếu.

| Nhóm | Số câu | 50 | 100 | Chênh lệch | Khoảng tin cậy 95% |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Tất cả | 7.635 | 0,2425 | 0,2485 | +0,0060 | [+0,0049; +0,0071] |
| Một ảnh tham chiếu | 6.629 | 0,2682 | 0,2743 | +0,0062 | [+0,0051; +0,0074] |
| Nhiều ảnh tham chiếu | 1.006 | 0,0738 | 0,0782 | +0,0045 | [+0,0019; +0,0077] |

### Thời gian và bộ nhớ

| Hiệu năng | Phần 1 | Phần 2 |
| :--- | ---: | ---: |
| Số truy vấn | 3.818 | 3.817 |
| Độ trễ rerank và trộn trung bình (ms) | 3.152 | 3.175 |
| Độ trễ P95 (ms) | 4.545 | 4.564 |
| RAM / VRAM đỉnh khi rerank (MB) | 5.874 / 10.963 | 6.011 / 10.972 |
| Mã hóa truy vấn (truy vấn/giây, lô 32) | 80,7 | 81,6 |
| Thời gian indexing offline (giây) | 1.086 | 1.086 |
| Tổng thời gian (giây) | 14.237 | 14.665 |

Độ trễ rerank và trộn bình quân có trọng số là 3.164 ms/truy vấn. Mỗi phần tự dựng index ngoại tuyến. [Manifest](../../outputs/kaggle_runs/pinpoint_v10_d100/run.json) ghi 3.571.807.232 tham số, `fallback_mode: false` và `valid_for_submission: true`. Cờ này chỉ xác nhận điều kiện kỹ thuật.

### Tái lập và kiểm tra bản xuất

Mỗi notebook xử lý xen kẽ một nửa số câu và tự dựng chỉ mục. Lượt D100 dùng adapter từ dataset riêng tư của `huytrnngl`.

```powershell
$d100 = @('--owner', 'huytrnngl', '--config', 'configs/shared_qwen_lora_v10_d100.yaml', '--adapter-dataset', 'huytrnngl/cs419-reranker-lora-v10')
python kaggle/build_pinpoint_shared_qwen.py @d100 --part 1/2 --slug cs419-pinpoint-v10-d100-part1
python kaggle/build_pinpoint_shared_qwen.py @d100 --part 2/2 --slug cs419-pinpoint-v10-d100-part2
```

Nếu phiên bị ngắt, dùng `--resume-from` với cùng `--part`. Sau khi tải đủ hai phần, gộp và chấm cục bộ. Script kiểm tra mã nguồn, cấu hình, trọng số, kho ảnh và độ phủ truy vấn.

```powershell
$data = "outputs/kaggle_pinpoint/v7-partition-input/pinpoint_gallery/pinpoint"
$parts = "outputs/kaggle_runs/pinpoint_v10_d100_parts"
python kaggle/merge_pinpoint_parts.py --data-dir $data --output outputs/kaggle_runs/pinpoint_v10_d100 $parts/part1/pinpoint_shared_qwen $parts/part2/pinpoint_shared_qwen
python scripts/score_pinpoint.py --run-dir outputs/kaggle_runs/pinpoint_v10_d100 --data-dir $data --config configs/shared_qwen_lora_v10_d100.yaml --ablations
```

- [ZIP nộp Codabench](../../outputs/kaggle_runs/pinpoint_v10_d100/export/codabench_submission.zip), SHA-256 `80a425dbe471b4f3631a6791b039be651907596c2c2a9f9d6d673c38f58a58f7`. Đã qua `check_export`: 7.635 truy vấn, 50 ảnh mỗi câu, mọi ID thuộc gallery. ID truy vấn dựng theo quy tắc đã xác minh ở [Q4](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta), chưa so lại với `queries.csv` của phase. Chấm lại từ chính ZIP cho đúng Overall 0,248496.
- [Điểm](../../outputs/kaggle_runs/pinpoint_v10_d100/pinpoint_metrics.json), [so sánh 50 và 100](../../outputs/kaggle_runs/pinpoint_v10_d100/depth_compare_50_100.json), Stage 2 gộp SHA-256 `8e0447da1dcae02dbaf89a54b01857f2a0719f3110972fde1f4daa8e3562d368`.

## Chẩn đoán V5 đến CORE

**Stage 1 chỉ đưa 39,5% ảnh đúng vào top 50 trên PinPoint.** V5 đến CORE chỉ thay reranker nên Recall@50 giữ nguyên trên cùng danh sách ứng viên. V5 tăng Overall CIRR val từ 0,6875 lên 0,7491 nhưng giảm trên PinPoint từ 0,2360 xuống 0,2272. Visual 1.212 khi đó thiếu đối chứng zero-shot.

Ngày 24/12, Thắng yêu cầu tính lại trên CPU tại `79ea9b6` có thay đổi, dùng [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml). Phân tích gồm CIRR val 4.181 câu, Visual 1.212 và 31.586 câu train V9-C. Trên PinPoint đủ tập và mẫu 1.000 câu, chỉ phân tích xếp hạng đã khóa và chấm một lần cách trộn đã chọn trên Visual (DR-02). Không nạp model hay tạo bản xuất. Lượt nguồn có `fallback_mode: false`, lượt này có `valid_for_submission: false`.

### PinPoint đủ 7.635 câu

Hàng zero-shot lấy từ [log ngày 15/12](2026-12-15-cirr-condition-compare.md#chấm-toàn-câu-trên-pinpoint). Ranking của lượt đó không có trên máy nên chưa tính lại hay so ghép cặp được.

| Hệ thống | Overall | mAP@10 | Recall@10 | Recall@50 |
| :--- | ---: | ---: | ---: | ---: |
| Stage 1 Qwen embedding | 0,2115 | 0,1775 | 0,2352 | 0,4126 |
| Zero-shot reranker, sau trộn | **0,2360** | 0,2093 | 0,2672 | 0,4126 |
| V5, sau trộn | 0,2272 | 0,1972 | 0,2513 | 0,4126 |
| V6, sau trộn | 0,2256 | 0,1945 | 0,2478 | 0,4126 |
| V7, sau trộn | 0,2300 | 0,2005 | 0,2554 | 0,4126 |
| Xếp lại hoàn hảo top 50 | 0,3982 | 0,4551 | 0,3972 | 0,4126 |

- Trên bốn hệ thống có đủ hai số đo, mẫu 1.000 cho Overall cao hơn toàn tập 0,0041 đến 0,0060. V9-C đạt 0,2362 và CORE đạt 0,2358 trên mẫu này, nên không so trực tiếp với 0,2360 của toàn tập.
- V9-C trừ V7 là +0,0022 [−0,0008; +0,0049]. CORE trừ V9-C là −0,0005 [−0,0029; +0,0019]. Bootstrap theo nhóm ảnh tham chiếu.

- 27,4% câu thiếu ảnh đúng trong top 50. Riêng câu hai ảnh, chỉ 12,8% ảnh đúng nằm trong top 50 và 60,7% câu thiếu toàn bộ ảnh đúng.

### Dữ liệu và loss của V9-C

- 94,0% query CIRR có một ảnh đúng. PinPoint có trung bình 8,72 ảnh đúng mỗi query. 56,4% lượt train chỉ có một ảnh đúng.
- Tỷ trọng loss sau warmup là đích gốc 36,5%, dương bổ sung 4,4%, âm 44,5%, rank 13,7%, KD 0,9%. Theo nguồn, CIRR 55,9%, MERIT 34,2%, FashionIQ 3,6%. Đây là tỷ trọng giá trị loss, không phải độ lớn gradient.
- 20,1% lượt cặp KD còn gradient, 13,1% bị student xếp ngược. 14.094/26.453 cặp có cả hai ảnh trong top 50 của Stage 1.
- Trong top 20 của teacher, 14,4% ảnh âm CIRR và 24,4% ảnh âm MERIT có điểm 8B từ 0,5. Đây là nghi vấn âm giả, chưa rà bằng mắt.

### Ghép BGE-VL-large vào Stage 1, CIRR val

| Stage 1 | Overall | mAP@10 | Recall@10 | Recall@50 |
| :--- | ---: | ---: | ---: | ---: |
| Qwen embedding | 0,6533 | 0,6100 | 0,8720 | 0,9708 |
| BGE-VL-large | 0,5955 | 0,5500 | 0,8225 | 0,9514 |
| RRF k = 60 | 0,6630 | 0,6204 | 0,8811 | 0,9751 |

RRF trừ Qwen là +0,0097 [+0,0021; +0,0172]. BGE tìm lại 54 trong 122 query mà Qwen bỏ sót. Tổng tham số theo phép cộng là 3.964.558.593, thêm LoRA hạng 32 là 3.999.423.745. Chưa kiểm kê bằng auditor.

### Trộn bằng logit chuẩn hóa

Chọn alpha 0,75 theo trung bình ba model trên Visual 1.212, tăng Overall 0,0051 đến 0,0056 nhưng cả ba khoảng tin cậy chứa 0. Chấm một lần trên PinPoint cho V9-C +0,0002, CORE +0,0011, V7 +0,0013. Cả ba khoảng chứa 0.

### So sánh teacher 8B và LoRA

Phép so này chỉ dùng train, CIRR val, Visual 1.212 và 110 câu MERIT giữ riêng. Không dùng nhãn PinPoint.

| So trên cùng query và cùng tập ứng viên | 2B gốc | LoRA V5 | LoRA V7 | LoRA V8 | 8B gốc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CIRR val, 410 query, Recall@1 | 0,563 | 0,651 | 0,634 | — | 0,651 |
| CIRR val, 410 query, MRR | 0,703 | 0,766 | 0,758 | — | 0,767 |
| MERIT giữ riêng, 97 query, MRR | — | 0,739 | 0,804 | 0,820 | 0,901 |
| Tương quan điểm với độ giống ảnh tham chiếu, 445 query CIRR val | +0,429 | −0,014 | −0,017 | — | +0,372 |

- MRR của 8B trừ V8 trên MERIT là +0,080 [+0,018; +0,141]. Trên CIRR, 8B trừ V5 là +0,0015 [−0,0308; +0,0339].
- Ảnh âm CIRR đều lấy từ nhóm ảnh của CIRR. 49,9% trong số đó giống ảnh tham chiếu hơn cả ảnh đích. Trong top 50 của Stage 1 trên CIRR val, ảnh đích đứng ở phân vị 0,698 về độ giống ảnh tham chiếu.
- Trung bình logit 50% reranker gốc và 50% LoRA trên CIRR val đạt Overall 0,7593 với V5, hơn V5 +0,0099 [+0,0057; +0,0139]. Với V7 là 0,7477, hơn V7 +0,0093 [+0,0053; +0,0133]. Đây là trộn điểm, chưa phải giảm hệ số adapter.
- V9-C dùng 24.174 trong 232.820 lượt chấm của 8B. KD bỏ MERIT hoàn toàn và chỉ chạm 129/500 query FashionIQ, 57/470 M-FashionIQ. Ngưỡng `min_p` 0,3 loại 57% và 86% query của hai nguồn này.
- Trên 120 query FashionIQ của Visual 1.212, V9-C chỉ rerank đạt Overall 0,4856, thấp hơn Stage 1 (0,5180). Sau trộn là 0,5366.
- Cộng thêm điểm S1 vào 8B không cho teacher tốt hơn (ngoài CIRR, MRR 0,7284 so với 0,7242 khi thêm trọng số 0,25).

Kết quả gợi ý học cả danh sách 20 ảnh từ 8B trên reranker gốc và cân bằng nguồn. Xem [thiết kế V10](#huấn-luyện). Các đề xuất đối chiếu zero-shot với V9-C trên 1.000 câu và thử RRF trên Visual 1.212 chưa có kết quả trong lượt này.

<details><summary>Lệnh chẩn đoán ngày 24/12, script đã gỡ</summary>

```powershell
$env:PYTHONIOENCODING = "utf-8"
$d = "outputs/pinpoint_diagnosis_20261224"
foreach ($s in "pinpoint_decomposition","train_audit","cirr_rrf","calibration","fusion_check") { .venv/Scripts/python.exe -B "$d/$s.py" }
```

Script và đầu ra đã xóa ngày 24/12/2026. Các script bổ sung gồm `teacher_quality`, `same_query`, `teacher_use`, `interp_ci`, `external_teacher`, `shortcut`, `teacher_mix` và `visual_by_source`.

</details>
