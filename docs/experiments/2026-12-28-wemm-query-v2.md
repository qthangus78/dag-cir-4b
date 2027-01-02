# 28/12/2026 — WeMM Query LoRA V2-B, V2-C và V2-D

**Nhóm chọn V2-D với hệ số giữ β = 1 và độ mạnh 0,5** theo [ADR 0037](../decisions/0037-wemm-v2d-v12d.md#wemm-query-v2-d). Với reranker V10, V2-D tăng Overall trên val 0,007344 so với WeMM gốc. V2-C đạt 0,556273 so với 0,555002 của V2-D, nhưng khoảng tin cậy của chênh lệch giữa hai bản chứa 0. V2-B chưa cho thấy cải thiện rõ.

[V2-B](#v2-b) · [V2-C](#v2-c) · [V2-D](#v2-d) · [Lệnh và nguồn từng lượt](#lệnh-và-nguồn-từng-lượt) · [Ghép V2-D với V12-D](2026-12-29-wemm-v2d-v12d.md)

## So sánh trên val

Nhóm chọn cấu hình trên `data/cir/val` gồm 1.403 câu và 62.434 ảnh. V10 chấm 100 ứng viên. Khoảng 95% dùng bootstrap ghép cặp 4.000 lần theo nhóm ảnh tham chiếu, seed 42. Điểm trên tập dùng để chọn có thể lạc quan.

| Cấu hình | Recall của 100 ảnh | Overall | mAP@10 | Recall@10 | Recall@50 | Δ Overall và khoảng 95% |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Gốc | 0,894287 | 0,547658 | 0,505754 | 0,701236 | 0,867496 | — |
| Vòng hai | 0,901655 | 0,547117 | 0,504078 | 0,701882 | 0,873885 | −0,000541 [−0,003718 đến +0,002481] |
| LoRA V2-B, 1,0 | 0,909606 | 0,549174 | 0,505037 | 0,706433 | 0,879357 | +0,001516 [−0,005426 đến +0,008095] |
| LoRA V2-C, 0,5 | 0,910702 | 0,555346 | 0,511848 | 0,712679 | 0,881453 | +0,007688 [+0,003239 đến +0,012149] |
| **LoRA V2-C, 1,0** | 0,915331 | **0,556273** | 0,511183 | 0,707428 | 0,882233 | **+0,008616 [+0,001648 đến +0,015302]** |
| **V2-D, hệ số 1, độ mạnh 0,5** | 0,908823 | **0,555002** | 0,512446 | 0,713784 | 0,878870 | **+0,007344 [+0,003553 đến +0,011269]** |
| LoRA V2-B + vòng hai | 0,909667 | 0,546809 | 0,502758 | 0,706760 | 0,877178 | −0,000849 [−0,007923 đến +0,005826] |
| LoRA V2-C, 1,0 + vòng hai | 0,908732 | 0,550991 | 0,506507 | 0,703466 | 0,879286 | +0,003333 [−0,003438 đến +0,009945] |

V2-D ở 0,5 so với V2-C ở cùng độ mạnh chênh −0,000344 [−0,002942 đến +0,002255]. So với V2-C ở 1,0, chênh lệch là −0,001271 [−0,006508 đến +0,004375].

### Theo nguồn dữ liệu

MERIT và FashionIQ đóng góp phần lớn mức tăng. V1 và V2-D dùng độ mạnh 0,5, V2-B và V2-C dùng 1,0. Bảng ghi Δ Overall so với WeMM gốc và khoảng 95% theo nguồn, chưa hiệu chỉnh cho nhiều phép so sánh.

| Nguồn | Câu | V1 | V2-B | V2-C | V2-D |
| :--- | ---: | :--- | :--- | :--- | :--- |
| MERIT, hai ảnh | 110 | +0,065593 [+0,032705 đến +0,099482] | **+0,075470** [+0,038338 đến +0,114996] | **+0,079483** [+0,043351 đến +0,118837] | **+0,074709** [+0,038898 đến +0,112900] |
| FashionIQ | 120 | +0,008535 [−0,005679 đến +0,021559] | +0,009393 [−0,007717 đến +0,026281] | **+0,020058** [+0,004486 đến +0,038259] | **+0,010742** [+0,002946 đến +0,019655] |
| CIRCO | 151 | +0,001096 [−0,003534 đến +0,006442] | +0,001471 [−0,007437 đến +0,010776] | +0,003264 [−0,005260 đến +0,012515] | +0,000122 [−0,001965 đến +0,002267] |
| LaSCo | 140 | −0,004994 [−0,024603 đến +0,009490] | +0,001265 [−0,019584 đến +0,021595] | +0,010618 [−0,015373 đến +0,036447] | +0,000398 [−0,015812 đến +0,011570] |
| CIRR | 700 | −0,002957 [−0,009384 đến +0,002884] | −0,004142 [−0,011714 đến +0,003346] | +0,002426 [−0,004885 đến +0,009970] | +0,002101 [−0,000770 đến +0,005064] |
| M-FashionIQ | 30 | −0,006097 [−0,034740 đến +0,014730] | −0,011313 [−0,062116 đến +0,028590] | −0,004426 [−0,068000 đến +0,059600] | −0,020189 [−0,067221 đến +0,012555] |
| i-CIR | 152 | −0,012925 [−0,025348 đến −0,002590] | **−0,030851** [−0,061065 đến −0,005011] | −0,018286 [−0,046118 đến +0,006614] | −0,002860 [−0,006786 đến +0,000477] |

## PinPoint sau khi khóa cấu hình

Chỉ báo cáo trên cùng mẫu 1.000 câu như [V1](2026-12-28-wemm-query-lora.md), gồm 868 câu một ảnh và 132 câu hai ảnh (DR-02). Các lượt chạy lại cho điểm gốc hơi khác nhau. Mỗi dòng dưới dùng đúng mốc Overall của lượt tương ứng.

| Lượt | Gốc | LoRA | Gốc + vòng hai | LoRA + vòng hai |
| :--- | ---: | ---: | ---: | ---: |
| [V2-B](#v2-b) | 0,263730 | 0,264071 | 0,267696 | 0,266157 |
| [V2-C](#v2-c) | 0,263737 | 0,262761 | 0,267808 | 0,264127 |
| [V2-D](#v2-d) | 0,264419 | 0,266069 | 0,267308 | 0,267455 |

## V2-B

**Giữ WeMM + V10 gốc ở lượt này.** Theo Recall@100, nhóm chọn checkpoint cuối ở độ mạnh 1,0. Chênh lệch Overall so với V1 là −0,001392 [−0,005903 đến +0,002724]. Dữ liệu và loss đổi cùng lúc nên chưa tách được tác động.

- Cấu hình riêng nằm trong `wemm_lora_v2b.yaml` trong notebook tại `outputs/wemm_lora_v2b/`. Ngưỡng sigmoid trên train là cosine 0,4482.
- [V11-B](../decisions/0028-reranker-lora-v11.md#v11-b) (SHA-256 `0a87c7de…`) có 9.770 câu train, 160 câu giữ riêng đo KL. Dùng `KL + 0,25 × BCE + 0,1 × InfoNCE` với trọng số nhãn cho BCE và InfoNCE. InfoNCE che tham chiếu, ảnh đúng và bản sao, ảnh có điểm 8B từ 0,5 và top 100 WeMM chưa chấm.

Với 2.580 câu train và 90 câu probe, LoRA đọc câu phát hành còn 8B chấm câu viết lại. Nhật ký ban đầu ghi Claude cho 2.580 câu train. [ADR 0028](../decisions/0028-reranker-lora-v11.md) xếp các câu này vào lô 24/12 mà nhóm xác nhận dùng Qwen3.8-27B. Cần đối chiếu nguồn khi khai báo.

Với `merit:train:9380`, ảnh đúng đầu tiên từ ngoài top 50 lên hạng 1. Với `icir:phaistos_disk:4:1`, ảnh đúng từ hạng 1 xuống 8. [V11](2026-12-28-reranker-lora-v12d.md#v11) cũng giảm ở i-CIR. Có thể do train thiếu i-CIR, chưa kiểm chứng. Hướng thử trên val là đo cách D qua V10. Nếu chỉ bật LoRA cho câu nhiều ảnh, cần kiểm chứng trên dữ liệu khác vì ý tưởng xuất phát từ val.

### Cách trình bày hai ảnh

Trên 110 câu MERIT sau khi khóa cấu hình, nhóm chỉ đo lượt tìm đầu trước V10. B, C và D đều vượt A với WeMM gốc. V2-B học theo A và chưa cho thấy khác biệt rõ.

| Cách | WeMM gốc: Overall | Recall@100 | Δ so với A | LoRA V2-B: Overall | Δ so với A |
| :--- | ---: | ---: | :--- | ---: | :--- |
| A, cách gốc | 0,273263 | 0,783030 | — | 0,512465 | — |
| B, câu lệnh theo số ảnh | 0,329101 | 0,793636 | +0,055838 [+0,019672 đến +0,093864] | 0,502897 | −0,009568 [−0,027415 đến +0,007176] |
| C, nhãn `[REF1]`, `[REF2]` | 0,356359 | 0,833030 | +0,083096 [+0,045885 đến +0,121463] | 0,515717 | +0,003253 [−0,019699 đến +0,026785] |
| D, cả hai | 0,381191 | 0,825455 | **+0,107927** [+0,061803 đến +0,156027] | 0,500470 | −0,011995 [−0,040559 đến +0,016272] |

### PinPoint V2-B

| Cấu hình | Overall | mAP@10 | Recall@10 | Recall@50 | NegRecall@10 | Ling. Sens. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gốc | 0,263730 | 0,238323 | 0,294829 | 0,468326 | 0,06850 | 0,12154 |
| Vòng hai | 0,267696 | 0,241222 | 0,297534 | 0,480189 | 0,07060 | 0,11875 |
| LoRA V2-B | 0,264071 | 0,239778 | 0,299374 | 0,473141 | 0,07780 | 0,10655 |
| LoRA V2-B + vòng hai | 0,266157 | 0,240983 | 0,300086 | 0,483827 | 0,07720 | 0,10822 |

LoRA V1 đạt 0,266728 trên cùng mẫu. Danh sách WeMM trùng trung bình 99,46% với danh sách đã lưu.

## V2-C

**Val chọn độ mạnh 1,0.** V2-C là bản đầu tiên có cận dưới 95% của mức tăng so với WeMM gốc lớn hơn 0. Trên val, V2-C hơn V1 +0,005707 [+0,000714 đến +0,010345] và hơn V2-B +0,007100 [+0,003915 đến +0,010600].

- [Thiết kế](../decisions/0037-wemm-v2d-v12d.md#wemm-query-v2-d) bổ sung nhãn Qwen 32B, dùng đúng câu 8B đã chấm và cách D. Đọc `loss`, `layout`, `validation_queries`, `schedule`, `expected` từ [V2-D](../../configs/wemm_lora_v2d.yaml). Ngưỡng sigmoid trên train là cosine 0,4641.
- Gói V11-C có 10.493 câu train và 160 câu giữ riêng đo KL. V10 so hai mức 0,5 và 1,0, dùng lại 195.572 điểm V2-B đã đối chiếu mẫu. Nhóm chọn Overall cao hơn nếu cận dưới 95% của mức tăng vượt 0.

### PinPoint V2-C

| Cấu hình | Overall | mAP@10 | Recall@10 | Recall@50 | NegRecall@10 | Ling. Sens. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gốc | 0,263737 | 0,238323 | 0,294829 | 0,468397 | 0,06850 | 0,12154 |
| Vòng hai | 0,267808 | 0,241275 | 0,297505 | 0,480891 | 0,07030 | 0,11853 |
| LoRA V2-C | 0,262761 | 0,238314 | 0,296591 | 0,469599 | 0,07670 | 0,11227 |
| LoRA V2-C + vòng hai | 0,264127 | 0,239444 | 0,297128 | 0,479294 | 0,07590 | 0,11036 |

Overall theo số ảnh tham chiếu, bootstrap 2.000 lần theo nhóm câu gốc, seed 42.

| Cấu hình | 868 câu một ảnh | 132 câu hai ảnh |
| :--- | ---: | ---: |
| Gốc | 0,292277 | 0,076023 |
| LoRA V1 | 0,2953 | 0,0786 |
| LoRA V2-B | 0,2917 | 0,0825 |
| LoRA V2-C | 0,290822 | 0,078232 |

| So sánh | 1.000 câu | Một ảnh | Hai ảnh |
| :--- | :--- | :--- | :--- |
| V2-C − gốc | −0,000976 [−0,005340 đến +0,003294] | −0,001455 [−0,005870 đến +0,003381] | +0,002209 [−0,003701 đến +0,008859] |
| V2-C − LoRA V1 | **−0,003966** [−0,006372 đến −0,001553] | −0,004510 [−0,007346 đến −0,001973] | −0,000397 [−0,004883 đến +0,004956] |
| V2-C − LoRA V2-B | −0,001310 [−0,003655 đến +0,001191] | −0,000836 [−0,003454 đến +0,001746] | −0,004276 [−0,010186 đến +0,000905] |

### Đối chiếu V1, V2-B và V2-C

V1 dùng 0,5, V2-B và V2-C dùng 1,0 nên chênh lệch gộp ảnh hưởng của độ mạnh, dữ liệu và loss.

| | V1, 0,5 | V2-B, 1,0 | V2-C, 1,0 | V2-C, 0,5 |
| :--- | ---: | ---: | ---: | ---: |
| Cosine trung bình với truy vấn gốc, val | 0,9643 | 0,9005 | 0,8982 | TODO |
| Top 50 PinPoint giữ lại so với bản gốc | 87,9% | 79,9% | 80,6% | 88,4% |
| Δ Overall val, 1.403 câu | +0,0029 | +0,0015 | +0,0086 | +0,0077 |
| Δ Overall val, MERIT và FashionIQ, 230 câu | +0,0349 | +0,0402 | +0,0480 | +0,0416 |
| Δ Overall val, 1.173 câu còn lại | −0,0035 | −0,0062 | +0,0007 | +0,0009 |
| Δ Overall PinPoint, 1.000 câu | +0,0030 | +0,0003 | −0,0010 | +0,0008 |

- Cùng mức 0,5 trên val, V2-C hơn V1 +0,0048 [+0,0013 đến +0,0083]. Cùng mức 1,0, V2-C hơn V2-B +0,0071 [+0,0038 đến +0,0106].
- **Đo bổ sung ở 0,5 trên 1.000 câu PinPoint** (vẫn khóa 1,0). Overall 0,265191, mAP@10 0,239560, Recall@10 0,295298, Recall@50 0,472331. Một ảnh 0,293857, hai ảnh 0,076625.
  - So với bản gốc, mức tăng là +0,0008 [−0,0020 đến +0,0039]. So với mức 1,0, chênh lệch là **+0,0024 [+0,0002 đến +0,0049]**. So với V1 ở 0,5, chênh lệch là −0,0015 [−0,0033 đến +0,0006].
  - Bản gốc đạt 0,264419 khi chạy lại và 0,263737 trước đó. Chênh 0,0007 gần bằng mức tăng +0,0008.
  - Lượt chạy mất 28,7 phút, chấm thêm 1.131 cặp. Danh sách WeMM trùng 99,33%, V10 lệch trung bình 0,00737. SHA-256 nguồn `0d6732eb41c2ce07569581a0428bb003da8cef236f0d53b7ec0b5c1497df5215`. Kết quả ở `artifacts/kaggle/cs419-wemm-v2c-pinpoint-s050/run-v1/`.
- Trên PinPoint, số ảnh sai gây nhầm trong top 10 tăng ở cả ba bản, từ 0,684 lên 0,755, 0,777 và 0,766 mỗi câu. V2-C ở mức 0,5 là 0,742. Khoảng 95% của cả ba mức tăng đều trên 0.
- KL giữ riêng của cả ba bản thấp nhất ở epoch 1 rồi tăng nhẹ ở epoch 2.

- Val tăng chủ yếu ở MERIT và FashionIQ, đều có trong train. Kết quả trên 110 câu MERIT không lặp lại ở 132 câu hai ảnh PinPoint. Dữ liệu, câu và cách D đổi đồng thời nên chưa tách được tác động. Giữ lựa chọn theo val (DR-02).
- [Đề xuất](../research/2026-12-28-lora-generalization.md) bổ sung câu hai ảnh ngoài MERIT và nguồn ngoài train vào val. Notebook `bonguynvnl/cs419-wemm-v2c-pinpoint-s050` đã lưu vector gallery.

## V2-D

**Giữ vector truy vấn gần WeMM gốc.** [Cấu hình V2-D](../../configs/wemm_lora_v2d.yaml) dùng 10.493 câu có nhãn của V11-C, 4.000 câu CIRR chỉ học giữ vector và 160 câu giữ riêng. Mỗi hệ số β chạy một epoch. V10 so β bằng 1 và 4 ở độ mạnh 0,5 rồi thử β bằng 1 ở 1,0. Theo [quy tắc đã đặt](../decisions/0037-wemm-v2d-v12d.md#wemm-query-v2-d), chỉ tăng độ mạnh nếu cận dưới 95% của phần tăng thêm lớn hơn 0.

| Cấu hình | Overall | Δ so với gốc và khoảng 95% |
| :--- | ---: | :--- |
| Gốc | 0,547658 | — |
| **V2-D, hệ số 1, độ mạnh 0,5** | **0,555002** | **+0,007344 [+0,003553 đến +0,011269]** |
| V2-D, hệ số 4, độ mạnh 0,5 | 0,554176 | +0,006518 [+0,003065 đến +0,009997] |
| V2-D, hệ số 1, độ mạnh 1,0 | 0,553637 | +0,005979 [+0,001604 đến +0,010480] |
| V2-D đã chọn + vòng hai | 0,552469 | +0,004811 [+0,000441 đến +0,009158] |

- 4.000 câu giữ ít dịch chuyển. Trên i-CIR, V2-D có Δ Overall −0,003 so với −0,018 của V2-C ở 1,0. Khoảng 95% của chênh lệch chứa 0. Ở cùng mức 0,5 cũng chưa thấy khác biệt.
- MERIT và FashionIQ đóng góp phần lớn mức tăng. V2-D vừa giảm số epoch vừa thêm loss giữ nên chưa tách được tác động.
- [V12-D](2026-12-28-reranker-lora-v12d.md) vượt V10 trên val. Xem [lượt ghép hai adapter](2026-12-29-wemm-v2d-v12d.md).

### PinPoint V2-D

| Cấu hình | Overall | mAP@10 | Recall@10 | Recall@50 | NegRecall@10 | Một ảnh, 868 câu | Hai ảnh, 132 câu |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gốc | 0,264419 | 0,239142 | 0,295370 | 0,468121 | 0,0686 | 0,293049 | 0,076123 |
| Vòng hai | 0,267308 | 0,240991 | 0,297836 | 0,479787 | 0,0703 | 0,295936 | 0,079056 |
| **V2-D đã chọn** | 0,266069 | 0,240338 | 0,295634 | 0,472377 | 0,0725 | 0,294860 | 0,076657 |
| V2-D + vòng hai | 0,267455 | 0,241776 | 0,298476 | 0,482471 | 0,0739 | 0,296378 | 0,077197 |

Bootstrap 2.000 lần theo nhóm ảnh tham chiếu, seed 42.

V2-D hơn bản gốc +0,001650 [−0,000432 đến +0,004197], chưa đủ kết luận là tăng. So với V2-C ở 0,5 và 1,0, chênh lệch lần lượt là +0,000878 [−0,000917 đến +0,002705] và +0,003308 [+0,000362 đến +0,006619].

## Lệnh và nguồn từng lượt

Thắng chạy trên tài khoản Bảo (`bonguynvnl`), Claude Code dựng và đẩy notebook. Cả ba lượt dùng commit `2c6b361` có thay đổi, [cấu hình chung](../../configs/wemm_lora.yaml), một RTX PRO 6000 ngoại tuyến và BF16. Chưa đo độ trễ trung bình, P95 từng câu và RAM đỉnh.

- WeMM-Embedding-2B + V10, `fallback_mode: false`. [Ngân sách](../decisions/0027-wemm-v10.md#ngân-sách-suy-luận) gồm 3.987.925.824 tham số khi có LoRA, 3.956.665.152 ở bản gốc sau cắt từ vựng.
- `valid_for_submission: false` do chỉ đo tập con, WeMM chưa có trong `src/` và [nguồn câu, nhãn](../decisions/0031-one-train-set.md#nguồn-câu-viết-lại) chờ TA (CR-01, CR-02).

### Chạy V2-B

[Notebook riêng tư, phiên 2](https://www.kaggle.com/code/bonguynvnl/cs419-wemm-query-lora-v2-b). Phiên 1 bị dừng khi còn xếp hàng. Batch 32, mỗi lượt forward 8 câu. Lệnh `--v2b` thuộc phiên cũ. SHA-256 nguồn `e3d84153f42c29fbdc3b2e653e2d9f080bc461959d2880b94c6468480a217551`.

```powershell
python -B kaggle/build_wemm_lora.py --v2b --bao
# Trong thư mục notebook vừa dựng
kaggle kernels push -p . --accelerator NvidiaRtxPro6000 -t 32400
# Từ gốc repo
kaggle kernels output bonguynvnl/cs419-wemm-query-lora-v2-b -p artifacts/kaggle/cs419-wemm-query-lora-v2b/run-v2
```

- Tám bước trả mã 0 trong 197,4 phút, gồm mã hóa val 13,6, rerank 77,0, train 37,5, so sánh 15,3, wording 0,8, PinPoint 51,4. Chưa đo riêng chi phí lập chỉ mục.
- Train đủ 612/612 bước, 19.540 lượt câu, 603.678 lượt điểm teacher, không hết bộ nhớ, VRAM đỉnh 46,0 GB. KL trên tập giữ riêng là 0,317817 trước train, 0,246947 sau epoch 1, 0,250014 cuối epoch 2.
- Điểm tính lại khớp `lock.json`. SHA-256 khớp cho bốn tệp PinPoint và hai adapter. Xem `metrics_local.json` cho mọi K.
- `DatasetSplitGuard.assert_no_eval_overlap` kiểm tra 70.060 ID train cả trước và sau bỏ tiền tố nguồn. Độ trùng ID với registry PinPoint dưới ngưỡng.

### Chạy V2-C

Hai notebook riêng tư gồm [train và val](https://www.kaggle.com/code/bonguynvnl/cs419-wemm-query-lora-v2-c) và [PinPoint 1.000 câu](https://www.kaggle.com/code/bonguynvnl/cs419-wemm-v2c-pinpoint). SHA-256 nguồn lượt train `e8008200b07a49535de496b3bfb8db6f473203da9b886cb90d804edaf2e05964`, lượt PinPoint `340d0e9681eabfb2fefcb8b01cf05a5a0763eca6ec5555732267d652e2163fa8`.

```powershell
python -B kaggle/build_wemm_lora.py --v2c --bao
python -B kaggle/build_wemm_lora.py --v2c-pinpoint
python -B kaggle/build_wemm_lora.py --v2c-pinpoint --strength 0.5
# Trong thư mục notebook vừa dựng, lượt PinPoint
kaggle kernels push -p . --accelerator NvidiaRtxPro6000 -t 10800
# Từ gốc repo
kaggle kernels output bonguynvnl/cs419-wemm-query-lora-v2-c -p artifacts/kaggle/cs419-wemm-query-lora-v2c/run-v1
kaggle kernels output bonguynvnl/cs419-wemm-v2c-pinpoint -p artifacts/kaggle/cs419-wemm-v2c-pinpoint/run-v1
```

- Lượt train mất 63,1 phút, gồm mã hóa val 13,4, rerank 0,6 (dùng lại 195.572 điểm V10), train 40,5, so sánh 6,9, wording 0,8. Train đủ 656/656 bước, 20.986 lượt câu, 601.462 lượt điểm teacher, VRAM đỉnh 46,3 GB. KL trên tập giữ riêng là 0,317137 trước train, 0,240417 sau epoch 1, 0,245425 cuối epoch 2.
- Bước khóa đọc nhầm cấu hình V2-B nên bỏ qua PinPoint. Sau khi sửa và thêm test, khóa lại cục bộ và trong notebook PinPoint riêng cho cùng lựa chọn.
- PinPoint mất 53,3 phút, gồm khoảng 23 phút mã hóa lại 109.598 ảnh do chưa lưu vector.
- Danh sách WeMM trùng 99,46%, V10 lệch trung bình 0,00532 trên 50 cặp. SHA-256 khớp cho bốn tệp PinPoint và adapter. Xem `metrics_local.json` của hai lượt.

### Chạy V2-D

[Notebook riêng tư](https://www.kaggle.com/code/bonguynvnl/cs419-wemm-query-lora-v2d), phiên bản 1. VRAM đỉnh khi train 46,9 GB. SHA-256 nguồn `5c27e4a1820c46069905634e536aed12d35a17043aded2c118a08b6875f72884`.

```powershell
python -B kaggle/build_wemm_lora.py --v2d --bao
# Trong thư mục notebook vừa dựng
kaggle kernels push -p . --accelerator NvidiaRtxPro6000 -t 32400
# Từ gốc repo
kaggle kernels output bonguynvnl/cs419-wemm-query-lora-v2d -p artifacts/kaggle/cs419-wemm-query-lora-v2d/run-v1
```

- Mỗi LoRA chạy 328/328 bước với 10.493 câu có nhãn, 300.731 điểm teacher và 4.000 câu giữ. KL từ 0,317137 xuống 0,255059 (hệ số 1) và 0,260276 (hệ số 4).
- Ở độ mạnh 1,0, độ lệch (1 − cosine) theo hai hệ số lần lượt là 0,0087 và 0,0026 trên 4.000 câu giữ, 0,0872 và 0,0807 trên 160 câu giữ riêng. Ban đầu 0,0003, dưới ngưỡng dừng 0,02.
- Trên val ở độ mạnh 0,5, cosine trung bình với truy vấn gốc 0,9820, riêng i-CIR 0,9976.
- 8 bước trả mã 0 trong 107,1 phút, gồm mã hóa val 13,5, train 46,0, so sánh 4,7, PinPoint 40,1. V10 lệch trung bình 0,0069 trên 410 cặp. Hai adapter không có NaN.
- Số đầy đủ và SHA-256 nằm trong `metrics_local.json` của thư mục kết quả.
