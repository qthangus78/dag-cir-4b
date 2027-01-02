# 2026-12-30 — Gộp các câu cùng bộ ảnh trên PinPoint

**Gộp toàn bộ các câu cùng ảnh chưa cho thấy mức tăng rõ trên PinPoint** vì khoảng 95% chứa 0. Trên val, các câu cùng ảnh thường khác ý nên điểm giảm.

Thắng dùng CPU và điểm, vector đã lưu tại `2c6b361` có thay đổi cục bộ. Script dùng một lần ngoài repo. Mỗi giả thuyết khóa một cấu hình và thứ hạng trước khi mở nhãn. PinPoint chỉ để báo cáo (DR-02), `valid_for_submission: false`.

## Cấu trúc truy vấn

Từ câu và ảnh tham chiếu của 7.635 truy vấn, đếm được 1.260 bộ ảnh. Có 561 bộ gồm đúng 6 câu, thường là 6 cách viết cùng yêu cầu.

- 754 câu chỉ dùng ảnh sảnh tiệc `391a1672ebd6c82b9926ef9980e96d84`. Nhiều câu hỏi về áo, giày, hình xăm. Chỉ 11/754 câu có từ chỉ địa điểm như “ballroom”, “hall”, “dining”.
- 988 câu một ảnh dùng ảnh xuất hiện ở hơn 30 câu. Ngưỡng 30 chốt trước khi chấm (6 cách viết × tối đa 5 yêu cầu), chưa đủ kết luận sai ảnh.

## Gộp các câu cùng ảnh

Cộng `w / (60 + hạng)` giữa các câu cùng bộ ảnh theo cùng thứ tự, với `w` là Jaccard top 50. Khoảng 95% dùng bootstrap ghép cặp theo nhóm ảnh, 1.000 lần, seed 42.

| Tập | Câu | Overall gốc | Sau gộp | Chênh lệch [95%] |
| :--- | ---: | ---: | ---: | :--- |
| PinPoint đủ tập, WeMM + V10 | 7.635 | 0,258488 | 0,263911 | +0,005423 [−0,000615 đến +0,011195] |
| Một ảnh, trừ ảnh dùng ở hơn 30 câu | 5.641 | 0,314331 | 0,326139 | +0,011808 [+0,009136 đến +0,014647] |
| Một ảnh, ảnh dùng ở hơn 30 câu | 988 | 0,114746 | 0,089575 | −0,025171 [−0,053451 đến +0,015368] |
| Hai ảnh | 1.006 | 0,083932 | 0,081024 | −0,002908 [−0,011772 đến +0,004495] |
| Mẫu 1.000 câu, V2-D + V12-D 50 + 20 | 1.000 | 0,269612 | 0,269533 | −0,000079 [−0,003665 đến +0,003289] |
| Val, 50 + 20 thang cosine cố định | 1.403 | 0,568395 | 0,537078 | −0,031317 [−0,047751 đến −0,016719] |
| Val, câu cùng ảnh với câu khác | 382 | 0,642190 | 0,526955 | −0,115234 [−0,155395 đến −0,070268] |

## Ảnh hưởng của việc lấy mẫu

Trong mẫu 1.000 câu, 455 câu không có câu cùng ảnh, so với 39/7.635 ở đủ tập. Xét riêng 746 câu một ảnh dùng ở tối đa 30 câu, số câu cùng ảnh trung bình giảm từ 5,22 xuống 0,69 và 395 câu mất hết câu cùng ảnh.

| Pipeline | Câu cùng ảnh lấy từ | Overall gốc | Sau gộp | Chênh lệch [95%] |
| :--- | :--- | ---: | ---: | :--- |
| WeMM + V10 | Đủ tập | 0,317970 | 0,329726 | +0,011757 [+0,006116 đến +0,017835] |
| WeMM + V10 | Chỉ trong mẫu | 0,317970 | 0,318545 | +0,000576 [−0,002468 đến +0,003310] |
| V2-D + V12-D 50 + 20 | Chỉ trong mẫu | 0,325204 | 0,327243 | +0,002038 [−0,000287 đến +0,004472] |

[Kết quả V2-D + V12-D đủ 7.635 câu](2026-12-30-full-rounds.md) giữ nguyên nhóm 988 câu.

## Chỉ gộp khi hai danh sách đủ giống nhau

Theo quy tắc chốt trước, thử Jaccard top 50 từ 0 đến 0,8 bước 0,1 trên val. Ngưỡng nhỏ nhất giữ được Overall là 0,7 (+0,000073, chỉ 2 liên kết). Chấm PinPoint một lần sau khi khóa.

| Tập | Câu | Overall gốc | Sau gộp, ngưỡng 0,7 | Chênh lệch [95%] |
| :--- | ---: | ---: | ---: | :--- |
| PinPoint đủ tập, WeMM + V10 | 7.635 | 0,258488 | 0,259377 | +0,000889 [+0,000374 đến +0,001513] |
| Một ảnh, trừ ảnh dùng ở hơn 30 câu | 5.641 | 0,314331 | 0,315466 | +0,001135 [+0,000469 đến +0,001823] |
| Một ảnh, ảnh dùng ở hơn 30 câu | 988 | 0,114746 | 0,115009 | +0,000263 [−0,002398 đến +0,010185] |
| Hai ảnh | 1.006 | 0,083932 | 0,084054 | +0,000122 [−0,000484 đến +0,000802] |
| Mẫu, V2-D + V12-D 50 + 20 | 1.000 | 0,269612 | 0,270041 | +0,000430 [−0,000090 đến +0,001041] |

Mức tăng còn nhỏ. Val thiếu cụm câu viết lại để đánh giá ngưỡng.

## 50 + 20 thang cosine cố định trên val

Tính lại từ điểm đã lưu, dựng lại khớp 1.403/1.403 câu: Overall 0,568395. So với một lần 80 ảnh +0,001314 [−0,000756 đến +0,003491], so với 50 + 20 thang cũ +0,003662 [+0,001161 đến +0,006360].

Theo [ghi chú 25/11](../research/2026-11-25-sota-review.md), cần hỏi TA trước khi dùng các câu test khác để xếp hạng một câu.

## Kiểm tra ảnh tham chiếu

Với V2-D + V12-D, 50 + 20, quy tắc bỏ ảnh khi cosine ảnh–chữ dưới 0,221708 phát hiện 62,5% ảnh ghép sai nhưng bỏ nhầm 65 ảnh đúng. Chỉ dùng chữ tăng 0,029536 Overall trên mẫu 300 câu ghép sai, còn trên toàn bộ 1.403 câu val gốc giảm 0,011395 [−0,016305 đến −0,007267]. Giữ nguyên ảnh tham chiếu.

Trên 7.635 câu PinPoint, 706 câu bị đánh dấu. Overall giảm từ 0,263241 xuống 0,260871 khi chưa gộp và từ 0,270444 xuống 0,267674 khi gộp, chênh −0,002770 [−0,005725 đến +0,000065]. Chỉ báo cáo theo DR-02.

<details>
<summary>Lệnh lịch sử của Photo Check, mã và đầu ra riêng đã gỡ</summary>

Mã nguồn đóng gói có SHA-256 `db443171e8407cd4312baf5ccbea0c8c8e1a68cf4aa9ee5128afa18445cd3521`. Notebook chạy 26,9 phút trên RTX PRO 6000.

```powershell
.venv/Scripts/python.exe -X utf8 -B kaggle/photo_check.py
.venv/Scripts/python.exe -X utf8 -B kaggle/build_photo_check.py
kaggle kernels push -p outputs/photo_check/bao_notebook --accelerator NvidiaRtxPro6000 -t 6000
kaggle kernels output bonguynvnl/cs419-photo-check -p artifacts/kaggle/cs419-photo-check/run-v1
.venv/Scripts/python.exe -X utf8 -B kaggle/score_photo_check.py
```

</details>
