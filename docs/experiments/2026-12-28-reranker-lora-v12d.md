# 28/12/2026 — Reranker LoRA V11 và V12-D

**Val chọn V12-D.** Trên cùng 100 ứng viên WeMM, Overall đạt **0,558447**, hơn V10 **0,010789**. V11 thiếu nhãn nên chỉ dùng phân tích lỗi.

## V11

[V11](../../configs/reranker_lora_v11.yaml) dùng adapter hạng 32 trên Qwen3-VL-Reranker-2B gốc, `KL + 0,25 × BCE`, tốc độ học `1e-4` như V10. Từ [top 50 S1](2026-12-26-s1-top50-train.md), lấy 16 ảnh đầu theo 8B, 8 ảnh còn lại đứng đầu theo S1 và 8 ảnh ngẫu nhiên. Giữ trọn danh sách 20 ảnh.

### Lỗi dữ liệu và ảnh hưởng

[Bộ dựng V11](../decisions/0028-reranker-lora-v11.md#v11) ưu tiên một trong hai tập train, bỏ sót **6.303 nhãn dương và 7.532 nhãn âm** đã rà. Có 203 danh sách thiếu ảnh đúng và 5.837 câu có ảnh khác đứng trên ảnh đúng theo KL. Bộ lọc 8B cũng loại một số âm khó đã rà.

BCE chỉ có nhãn dương ở 1.602 câu LaSCo. Trên LaSCo val, `p_yes` trung bình của ảnh sai tăng 0,419 → 0,890 và Overall giảm 0,310021 → 0,269773 từ V10 sang V11. V11 hết giờ ở bước 530/610, nên chưa tách được tác động của nhãn, loss và số bước.

Trong 9.749 câu train có 916 câu MERIT test công khai và 2.565 câu thuộc lô viết lại 24/12. Toàn bộ MERIT test không còn độc lập với V11.

## V12-D

[V11-C](../decisions/0028-reranker-lora-v11.md#v11-c) dùng [tập train chung](../decisions/0031-one-train-set.md), ưu tiên nhãn đã rà, đưa ảnh đúng lên đầu KL và bổ sung nhãn Qwen 32B cùng điểm 8B. Trong 3.000 câu CIRR, 1.397 có nhiều ảnh đúng. Số danh sách thiếu ảnh đúng giảm từ 203 xuống 0.

[V12-D](../../configs/reranker_lora_v12d.yaml) [cân BCE](../../configs/reranker_lora_v12.yaml) để tổng trọng số hai lớp bằng nhau từng câu. Câu thiếu âm chỉ học KL, gồm 816 câu LaSCo. Sau cân còn 331.239 trong [331.328 cặp](../../outputs/reranker_lora_v11c/packs.json). Trên LaSCo val, `p_yes` trung bình của ảnh sai còn 0,322.

V11-C giữ 1.139 nhãn âm OACIRR đã bỏ khỏi train hiện tại. Lô 24/12 có 2.738 câu (1.851 MERIT, 887 FashionIQ), khớp ID và nội dung chuẩn hóa `train_text` với `data/external_cir/embed_v1/ready.json`. Nhóm và metadata cập nhật xác nhận Qwen3.8-27B viết lại lô này. Cần khai báo [nguồn câu và nhãn](../decisions/0031-one-train-set.md#nguồn-câu-viết-lại) và hỏi TA trước khi nộp.

## So sánh trên validation

Ba reranker chấm cùng 100 ảnh [WeMM gốc](2026-12-28-wemm-query-lora.md#kiểm-chứng-trên-wemm-và-v10) mỗi câu trên `data/cir/val` (1.403 câu, 62.434 ảnh). Điểm sau trộn, khoảng 95% từ bootstrap ghép cặp 4.000 lần theo nhóm ảnh hoặc đối tượng i-CIR, seed 42.

| Reranker | Overall | mAP@10 | Recall@10 | Recall@50 | Δ Overall so với V10 và khoảng 95% |
| :--- | ---: | ---: | ---: | ---: | :--- |
| V10 | 0,547658 | 0,505754 | 0,701236 | 0,867496 | Mốc đối chứng |
| V11, gói thiếu nhãn | 0,540747 | 0,495610 | 0,688460 | 0,863721 | −0,006911 [−0,012557 đến −0,001174] |
| **V12-D, gói V11-C** | **0,558447** | **0,516045** | **0,710485** | **0,870243** | **+0,010789 [+0,004915 đến +0,016722]** |

### Overall theo nguồn

| Nguồn | Câu | V10 | V11 | V12-D | Δ V12-D so với V10 và khoảng 95% |
| :--- | ---: | ---: | ---: | ---: | :--- |
| CIRR | 700 | 0,520439 | 0,517770 | 0,535465 | **+0,015027** [+0,006572 đến +0,024003] |
| i-CIR | 152 | 0,750195 | 0,726111 | 0,767683 | +0,017488 [−0,001162 đến +0,035987] |
| MERIT, hai ảnh | 110 | 0,468220 | 0,482767 | 0,485588 | +0,017368 [−0,012353 đến +0,047961] |
| CIRCO | 151 | 0,670449 | 0,668074 | 0,679362 | +0,008913 [−0,000130 đến +0,018273] |
| M-FashionIQ | 30 | 0,591820 | 0,580346 | 0,589665 | −0,002155 [−0,036007 đến +0,026744] |
| FashionIQ | 120 | 0,586455 | 0,589822 | 0,584154 | −0,002301 [−0,014790 đến +0,009026] |
| LaSCo | 140 | 0,310021 | 0,269773 | 0,300666 | −0,009355 [−0,034883 đến +0,015299] |

Chỉ CIRR có khoảng tăng nằm trọn trên 0, chưa hiệu chỉnh đa so sánh. Bỏ 144 câu val có ảnh V10 từng học, V11 vẫn kém V10 0,007699 Overall trên 1.259 câu.

Cận dưới 95% vượt 0 theo [ADR 0037](../decisions/0037-wemm-v2d-v12d.md#reranker-v12-d). Xem [lượt ghép V2-D](2026-12-29-wemm-v2d-v12d.md). PinPoint chỉ báo cáo sau khi khóa.

## Huấn luyện và kiểm tra checkpoint

Cả hai lượt dùng RTX PRO 6000, BF16, VRAM đỉnh 83,7 GB, giữ riêng 160 câu đo KL. Mỗi adapter có 34.865.152 tham số, ghép WeMM gốc có [3.956.665.152](../decisions/0027-wemm-v10.md#ngân-sách-suy-luận). `fallback_mode=false`, `valid_for_submission=false`.

| Phiên bản | Câu train | Cặp thực học | Bước | Phút train | KL đầu → cuối |
| :--- | ---: | ---: | ---: | ---: | :--- |
| V11 | 9.749 | 282.932 trên 325.395 | 530/610 | 331,5 | 0,183659 → 0,104779 |
| V12-D | 10.493 | 331.239 | 656/656 | 360,0 | 0,281385 → 0,155786 |

### Lượt V11

Thắng chạy [V11](https://www.kaggle.com/code/thngtrnnhquc/cs419-reranker-lora-v11) trước khi sửa bộ dựng, tại `3c1e677` có thay đổi. Kết quả `outputs/reranker_lora_v11/run1/`, tiền tố SHA-256 adapter `c157e8b0`.

```powershell
python -B kaggle/build_v11_pack.py
kaggle datasets create -p outputs/reranker_lora_v11/train --keep-tabular
kaggle datasets create -p outputs/reranker_lora_v11/eval --keep-tabular
python -B kaggle/build_reranker_lora_v11.py
kaggle kernels push -p outputs/reranker_lora_v11/cs419-reranker-lora-v11 --accelerator NvidiaRtxPro6000 -t 32400
```

### Lượt V12-D

Thắng chạy [notebook V12-D](https://www.kaggle.com/code/bonguynvnl/cs419-reranker-lora-v12d) do Claude Code dựng và đẩy tại `2c6b361` có thay đổi cục bộ. [Điểm validation](../../artifacts/kaggle/cs419-reranker-lora-v12d/run-v1/reranker_v12d/validation.json) và [checkpoint đã khóa](../../artifacts/kaggle/cs419-reranker-lora-v12d/run-v1/reranker_v12d/lock.json) ghi SHA-256 của adapter `983a7d2f674189140e8e6695ea6536aad6c34a7e643bf17388a70777fa74a011`.

```powershell
python -B kaggle/build_reranker_lora_v12.py --v12d
# Trong thư mục notebook vừa dựng
kaggle kernels push -p . --accelerator NvidiaRtxPro6000 -t 32400
# Từ gốc repo
kaggle kernels output bonguynvnl/cs419-reranker-lora-v12d -p artifacts/kaggle/cs419-reranker-lora-v12d/run-v1
```
