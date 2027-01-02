# 2026-12-29 — Chấm ít ảnh hơn và tìm lần hai cho V2-D + V12-D

**Chọn một lượt 80 ảnh theo [ADR 0038](../decisions/0038-second-round-v12d.md).** So với 100 ảnh, cận dưới 95% là −0,001105, đạt ngưỡng −0,002. Hai lượt 50 + 20 kém một lượt 70 ảnh trên val.

- Thắng chạy trên tài khoản Bảo (`bonguynvnl`), Claude Code dựng và đẩy. 1 × RTX PRO 6000 ngoại tuyến.
- Commit `2c6b361` có thay đổi. SHA-256 nguồn `9c2fb82a60ed45c07f3f738b9a2017d5600fb04e17eb49ba6e4108d15f186272`.
- [V2-D](2026-12-28-wemm-query-v2.md#v2-d) `keep_1` ở 0,5 + [V12-D](2026-12-28-reranker-lora-v12d.md), không train. Trộn như [lượt trước](2026-12-29-wemm-v2d-v12d.md). Vòng hai dùng top 10, ngưỡng 0,5 và thử β ở 0,25, 0,5 và 0,75.
- Chọn trên `data/cir/val` (1.403 câu, 62.434 ảnh). Mẫu 1.000 câu PinPoint chỉ để báo cáo sau khi khóa.
- [3.987.925.824 tham số](../decisions/0027-wemm-v10.md#ngân-sách-suy-luận), `fallback_mode: false`. Lượt đo tập con có `valid_for_submission: false`. [Nguồn câu và nhãn](../decisions/0031-one-train-set.md#nguồn-câu-viết-lại) chờ TA (CR-01, CR-02).

## Lệnh đã chạy

```powershell
python -B kaggle/build_wemm_rounds.py
# Trong thư mục notebook vừa dựng
kaggle kernels push -p . --accelerator NvidiaRtxPro6000 -t 7200
# Từ gốc repo
kaggle kernels output bonguynvnl/cs419-wemm-v2d-v12d-rounds -p artifacts/kaggle/cs419-wemm-v2d-v12d-rounds/run-v1
```

[Notebook riêng tư](https://www.kaggle.com/code/bonguynvnl/cs419-wemm-v2d-v12d-rounds), phiên bản 1.

## Kết quả

### Val, 1.403 câu, sau trộn

| Cách | Overall | mAP@10 | Recall@10 | Recall@50 | Ảnh đúng nằm trong số ảnh được chấm |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Một lần, 100 ảnh | 0,566479 | 0,524022 | 0,719013 | 0,879042 | 0,908823 |
| **Một lần, 80 ảnh** | 0,567082 | 0,524914 | 0,717822 | 0,875680 | 0,887433 |
| Một lần, 70 ảnh | 0,566928 | 0,525246 | 0,718060 | 0,869464 | 0,877323 |
| Hai lần, 50 + 20, cosine vector cũ | 0,564733 | 0,522786 | 0,718164 | 0,871336 | 0,880425 |
| Hai lần, 50 + 20, cosine vector mới | 0,556373 | 0,514073 | 0,713107 | 0,867137 | 0,880425 |

β được chọn là 0,25. Tỉ lệ ảnh đúng của 0,5 và 0,75 là 0,878885 và 0,880019.

Bootstrap ghép cặp 4.000 lần theo nhóm ảnh tham chiếu, seed 42. Khoảng theo nguồn chưa hiệu chỉnh cho việc xem nhiều nhóm. "Hai lần" dùng cosine vector cũ.

| Nhóm | Câu | 80 ảnh so với 100 ảnh | Hai lần so với một lần 70 ảnh |
| :--- | ---: | :--- | :--- |
| **Tất cả** | 1403 | +0,000603 [−0,001105 đến +0,002487] | −0,002195 [−0,004378 đến −0,000235] |
| CIRR | 700 | +0,001744 [−0,000126 đến +0,004022] | −0,001393 [−0,004746 đến +0,001586] |
| i-CIR | 152 | −0,000899 [−0,002939 đến +0,000206] | −0,003388 [−0,009416 đến +0,000774] |
| MERIT, hai ảnh | 110 | −0,005755 [−0,016802 đến +0,001893] | −0,006909 [−0,018138 đến −0,000288] |
| CIRCO | 151 | +0,002684 [−0,001359 đến +0,008586] | −0,000794 [−0,004720 đến +0,002511] |
| M-FashionIQ | 30 | +0,000025 [0 đến +0,000080] | −0,002440 [−0,008448 đến 0] |
| FashionIQ | 120 | +0,000769 [−0,001403 đến +0,003585] | −0,001789 [−0,004988 đến +0,000791] |
| LaSCo | 140 | +0,001323 [−0,007240 đến +0,012595] | −0,004044 [−0,014838 đến +0,002635] |

70 ảnh so với 100 ảnh: +0,000449 [−0,001411 đến +0,002423]. Hai lần so với 100 ảnh: −0,001747 [−0,003919 đến +0,000319].

### PinPoint, mẫu 1.000 câu sau khi khóa

| Cách | Overall | mAP@10 | Recall@10 | Recall@50 | NegRecall@10 | Một ảnh, 868 câu | Hai ảnh, 132 câu |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Một lần, 100 ảnh | 0,269958 | 0,245187 | 0,302169 | 0,474730 | 0,071900 | 0,299329 | 0,076465 |
| **Một lần, 80 ảnh** | 0,268445 | 0,244107 | 0,301295 | 0,469436 | 0,071600 | 0,297758 | 0,075434 |
| Một lần, 70 ảnh | 0,267847 | 0,243826 | 0,300650 | 0,466497 | 0,071100 | 0,297156 | 0,074904 |
| Hai lần, 50 + 20, cosine vector cũ | 0,269612 | 0,244748 | 0,302526 | 0,473855 | 0,072500 | 0,299246 | 0,074563 |

Bootstrap 2.000 lần theo nhóm ảnh tham chiếu, seed 42, so với 100 ảnh:

- 80 ảnh: −0,001514 [−0,002619 đến −0,000497].
- 70 ảnh: −0,002111 [−0,003459 đến −0,000846].

Val đã loại tìm lần hai. [Notebook bổ sung, phiên 1](https://www.kaggle.com/code/bonguynvnl/cs419-wemm-rounds-pinpoint) chỉ báo cáo chênh lệch trên PinPoint với β 0,25 và cosine cũ đã khóa.

- Một lần 70 ảnh: +0,001764 [+0,000088 đến +0,003247].
- Một lần 80 ảnh: +0,001167 [−0,000322 đến +0,002584].
- Một lần 100 ảnh: −0,000347 [−0,001634 đến +0,000644]. Riêng 132 câu hai ảnh: −0,001901 [−0,004900 đến −0,000121].

```powershell
python -B kaggle/build_wemm_rounds.py --pinpoint
kaggle kernels push -p outputs/wemm_rounds_pinpoint/bao_notebook --accelerator NvidiaRtxPro6000 -t 3600
kaggle kernels output bonguynvnl/cs419-wemm-rounds-pinpoint -p artifacts/kaggle/cs419-wemm-rounds-pinpoint/run-v1
```

Lượt này mất 6,3 phút, chấm mới 1.516 cặp. SHA-256 nguồn `d99f401b237cf03ad64e96334b99c0e257dbd001f264052a250b4ca0185b38d3`. Ba danh sách 70, 80 và 100 ảnh trùng hoàn toàn với notebook chính.

### Kiểm tra

- Cả 4 bước trả mã 0, tổng 18,8 phút: precheck 0,1, encode 13,6, compare 1,7, pinpoint 2,6.
- Overall của 100 ảnh ra lại đúng 0,566479. Danh sách 1.000 câu PinPoint ở mức 100 ảnh trùng hoàn toàn với lượt trước.
- Vector truy vấn val khớp lượt V2-D (cosine 1,000000 cho cả hai bộ).
- V12-D chấm lại 410 cặp val, lệch trung bình 0,00495, và 400 cặp PinPoint, lệch 0,00606. Ngưỡng dừng là 0,02.
- Tìm lần hai chỉ phải chấm mới 1.697 cặp, hết 41 giây. Các cặp còn lại đã có điểm từ lượt trước.
- Chưa đo độ trễ trung bình, P95 từng truy vấn và RAM đỉnh.
- Số đầy đủ và SHA-256 nằm trong `metrics_local.json` của thư mục kết quả.

## Nhận xét

- Trên val, hai lượt tăng tỷ lệ ảnh đúng từ 0,8773 lên 0,8804 so với một lượt 70 ảnh. Top 10 có 96 ảnh ngoài top 50 cũ, chỉ 5 ảnh đúng.
- Trong 167 câu giảm mAP, chỉ 9 câu có ảnh sai mới vào top 10. Các câu khác đổi thứ tự, có thể do khoảng min–max cosine thay đổi.
- So với một lượt 70 ảnh, chênh lệch của hai lượt là −0,002195 trên val và +0,001764 trên PinPoint. Mức 80 ảnh cũng thấp hơn 100 trên PinPoint (khoảng 95% loại 0). Giữ quyết định theo val (DR-02). Val đã dùng chọn cả hai adapter, β và cosine nên có thể lạc quan.
- 80 ảnh giảm 20% số cặp. Với 7.635 câu ở 34 cặp/giây, ước tính 5,0 giờ so với 6,2 giờ. Lượt này chưa đổi `configs/`.
