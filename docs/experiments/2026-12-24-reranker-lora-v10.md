# 2026-12-24 — LoRA V10 học thứ tự từ danh sách top 20 của Qwen 8B

- **Người chạy:** Thắng (tài khoản Kaggle `thngtrnnhquc`).
- **Câu hỏi / giả thuyết:** Train adapter mới trên Qwen reranker gốc, chủ yếu bằng thứ tự của Qwen 8B, có vượt CORE epoch 2 trên Visual 1.212 không? Thiết kế ở [ADR 0023](../decisions/0023-reranker-lora-v10.md).
- **Commit:** `79ea9b6` (bẩn). SHA-256 nguồn `1fd666c9df56f32d03b29b1b44fa1e603692ede5385a41a1959a850f60dd3b53`.
- **Config:** [reranker_lora_v10.yaml](../../configs/reranker_lora_v10.yaml) và [shared_qwen_huy_phuc.yaml](../../configs/shared_qwen_huy_phuc.yaml), không ghi đè.
- **Dữ liệu / split:** Train một epoch với 5.930 truy vấn, 136.136 cặp, 371 bước. Đánh giá trên Visual 1.212 với shortlist đã khóa `33596ba8…`.
- **Phần cứng:** 1 × RTX PRO 6000 Blackwell (95 GB), BF16. torch 2.11.0+cu130, transformers 5.24.1, peft 0.22.0.
- **Chế độ model:** `fallback_mode: false`.
- **Trạng thái xuất:** `valid_for_submission: false` vì đây là lượt chọn checkpoint trên validation.
- **Phạm vi báo cáo:** Đủ 1.212 truy vấn. Hai bảng đầu là số đo trực tiếp. Phần ghép adapter là số tính lại trên CPU từ `p_yes` đã lưu. Khoảng tin cậy tính bằng bootstrap theo cặp truy vấn, 4.000 lần.

## Lệnh đã chạy

```powershell
.\.venv\Scripts\python.exe -B kaggle/build_reranker_lora_v10.py --preflight
.\.venv\Scripts\python.exe -B kaggle/build_reranker_lora_v10.py
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run-v10 --timeout 25200 --accelerator NvidiaRtxPro6000
```

[Notebook](https://www.kaggle.com/code/thngtrnnhquc/cir-reranker-lora-v10), phiên 2. Phiên 1 dừng trước khi train vì mã kiểm tra lịch train tính khác nhau giữa Windows và Linux.

Kết quả nằm trong `artifacts/kaggle/cir-reranker-lora/download-v10/`. SHA-256 adapter `6bec8e19383343c9a23123bcd14d9d51c497c9f251e45bce6002dfd0b5eddeea`, ranking `9197ef8f9c8e729b97479a1e3d701a43e44fee7cb0e9dda47b9bff5903152e9a`.

## Kết quả

V10 sau fusion:

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,4967 | 0,4912 | 0,5130 | 0,5282 | 0,5307 |
| Recall | 0,3097 | 0,5873 | 0,7022 | 0,7948 | 0,8326 |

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

| KL với teacher trên 100 câu giữ riêng | Đầu | Giữa | Cuối |
| :--- | ---: | ---: | ---: |
| Cả 100 câu | 0,2569 | 0,1149 | 0,1090 |

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 3.571.807.232 |
| Độ trễ trung bình / truy vấn (ms), chia theo batch 4 | 1.444,58 |
| Độ trễ P95 / truy vấn (ms), chia theo batch 4 | 2.492,62 |
| RAM / VRAM đỉnh khi đánh giá | 8.216 MB / 10.280 MB |
| VRAM cấp phát khi train | 72,0 GB, không lần nào hết bộ nhớ |
| Thời gian indexing offline | Không dựng lại index, dùng shortlist đã khóa |
| Thời gian train / toàn bộ | 7.860 s / 9.919 s |

## Ghép điểm V10 và V9-C (tính lại trên CPU)

Lấy trung bình `p_yes` của hai adapter rồi đưa qua fusion hiện tại (α = 0,8). V9-C dùng epoch 2, epoch đã được chọn từ trước.

| Cách xếp hạng | Overall | So với CORE epoch 2 | Khoảng tin cậy 95% | Tổng tham số |
| :--- | ---: | ---: | :--- | ---: |
| V9-C epoch 2 | 0,547485 | −0,0015 | — | 3.571.807.232 |
| V10 | 0,548428 | −0,0005 | [−0,0101; +0,0090] | 3.571.807.232 |
| **V10 + V9-C** | **0,564861** | **+0,0159** | [+0,0090; +0,0231] | 3.606.672.384 |
| V10 + CORE epoch 2 | 0,564512 | +0,0156 | [+0,0092; +0,0223] | 5.016.082.432, **vượt trần 4B** |
| CORE epoch 2 + V9-C epoch 2 | 0,5497 | +0,0007 | — | vượt trần 4B |

V10 và V9-C cùng nằm trên `Qwen/Qwen3-VL-Reranker-2B`, nên bản ghép chỉ thêm một adapter. CORE dùng decoder của `Alibaba-NLP/core-reranker-2b`, nên ghép với CORE phải nạp thêm 1.409.410.048 tham số.

## Chia theo số ảnh đúng (tính lại trên CPU, sau khi có điểm PinPoint)

Overall sau fusion trên Visual 1.212, bootstrap theo nhóm ảnh tham chiếu, 4.000 lần.

| Số ảnh đúng | Số câu | CORE | V9-C | V10 | V10 + V9-C | V10 trừ CORE |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 599 | 0,5756 | 0,5703 | 0,5686 | 0,5891 | −0,0070 [−0,0225; +0,0089] |
| 2–3 | 373 | 0,5187 | 0,5245 | 0,5097 | 0,5330 | −0,0090 [−0,0249; +0,0067] |
| **Từ 4 trở lên** | 240 | 0,5226 | 0,5189 | **0,5477** | 0,5452 | **+0,0250** [+0,0120; +0,0386] |
| Riêng từ 7 trở lên | 67 | 0,5613 | 0,5531 | 0,5663 | 0,5702 | +0,0050 [−0,0146; +0,0251] |
| Từ 4 trở lên, chỉ CIRR | 71 | 0,3284 | 0,3242 | 0,3591 | 0,3510 | +0,0307 [+0,0011; +0,0611] |
| Từ 4 trở lên, chỉ i-CIR và CIRCO | 88 | 0,6589 | 0,6491 | 0,6883 | 0,6912 | +0,0295 [+0,0047; +0,0527] |

Visual 1.212 có trung bình 2,33 ảnh đúng mỗi câu, PinPoint có 8,72. Nhóm từ 4 ảnh đúng cho cùng kết luận với [PinPoint 1.000 câu](2026-12-24-pinpoint-v10-1000.md): V10 hơn hẳn CORE và V9-C, còn ghép thêm V9-C không tăng. Mức tăng của bản ghép trên Visual đến từ các câu có 1–3 ảnh đúng.

## Đối chiếu đường chạy chính thức

Reranker trong `src/` nạp V10 theo [shared_qwen_lora_v10.yaml](../../configs/shared_qwen_lora_v10.yaml), chấm lại ba truy vấn của Visual 1.212 rồi so với `p_yes` mà notebook train đã lưu. Mỗi truy vấn có 50 ứng viên. Ngưỡng đạt đặt trước là sai lệch trung bình dưới 0,01.

| Truy vấn | Ảnh tham chiếu | Sai lệch trung bình | Sai lệch lớn nhất | Tương quan | Trùng top 10 | Cùng hạng 1 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `icir:antique_wooden_secretary_desk:1:1` | 1 | 0,0088 | 0,0401 | 0,9990 | 9/10 | Có |
| `37337` (CIRR) | 1 | 0,0063 | 0,0218 | 0,9990 | 10/10 | Có |
| `merit:train:125` | 2 | 0,0082 | 0,0245 | 0,9977 | 9/10 | Có |

- **Đạt.** Reranker gốc lệch trung bình 0,0834 trên 10 ứng viên đầu của truy vấn i-CIR, nên phép so phân biệt được có và không có adapter.
- Đo trên GPU laptop 6 GB với BF16 và batch 1. Bảng embedding của token nằm trên CPU để vừa VRAM. Điểm không trùng từng số với bản chạy trên RTX PRO 6000, và chưa tách được phần lệch do phần cứng với phần lệch do batch.
- Phép đo này chỉ gồm Stage 2. Lượt chạy hai tầng bằng lệnh chính thức chưa được thử vì hai model không vừa GPU này.

## Nhận xét

- Theo tiêu chí đã đặt trước, V10 hòa với CORE epoch 2 và notebook chọn CORE. V10 đứng một mình chưa phải là cải thiện.
- V10 học được thứ tự của teacher. KL trên câu giữ riêng giảm 58%, phần lớn trong nửa đầu epoch.
- Trước fusion, V10 đạt 0,5525 còn CORE đạt 0,5304. Fusion nâng CORE nhưng hạ V10, rõ nhất ở i-CIR (0,7203 xuống 0,6891). `p_yes` của V10 ít phân tán hơn trong từng truy vấn (độ lệch chuẩn 0,182 so với 0,253), nên phần cosine kéo thứ hạng mạnh hơn. Khi mỗi model tự chọn α trên nửa số câu và chấm trên nửa còn lại, V10 đạt 0,5508 và CORE đạt 0,5495, vẫn là hòa.
- V10 mắc lỗi khác với các adapter trước. Ghép CORE với V9-C hoặc với một epoch CORE khác chỉ đạt tối đa 0,5518, còn mọi bản ghép có V10 đạt 0,563–0,565.
- Bản ghép được nghĩ ra sau khi xem kết quả và đo trên chính tập chọn model, nên mức tăng 0,016 có thể hơi lạc quan. Chưa có số đo trên PinPoint.
- Ví dụ AP@10 giảm: i-CIR `cushioned_stool:2:2` ("without cushion") −1,00. Ví dụ tăng: `merit:train:6568` (ghế có kiểu tựa lưng của ảnh 1 và màu của ảnh 2, thêm đệm có vân) +1,00.

## Bước tiếp theo

Nhóm đã chọn V10 đứng một mình, không dùng bản ghép V10 + V9-C ([ADR 0024](../decisions/0024-choose-lora-v10.md)). Việc còn lại là chạy đủ 7.635 câu PinPoint bằng cấu hình này.
