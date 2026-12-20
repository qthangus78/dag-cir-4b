# 2026-12-14 — Checklist Retry v2 trên shortlist ngoài

Codex chạy theo yêu cầu của Thắng. Commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. [Kế hoạch và SHA-256](../../artifacts/kaggle/external-cir/source32-retry-v2/plan.json) lưu ID phiên gốc, hash ZIP, hash notebook và số cặp chọn trên CPU. Mỗi thư mục có biên nhận `receipt.json`. Phiên Kaggle 1 của notebook retry tương ứng phương pháp v2.

## Phạm vi và câu hỏi

Đo tỷ lệ khôi phục phán quyết cho GT bị chấm âm, số ảnh âm khó bị chấm dương và tỷ lệ phản hồi hợp lệ sau retry. Dùng lại [lượt Source-ID v1](2026-12-14-external-source-32b.md) trên FashionIQ, M-FashionIQ và MERIT, tách train và val hoặc holdout. Không dùng PinPoint, không dựng lại index. Lựa chọn có sử dụng nhãn đối chứng, vì vậy tỷ lệ khôi phục chỉ mô tả tập đã chọn. Không đưa nhãn hay lý do chọn vào yêu cầu gửi cho model.

Kiểm tra ZIP, phát lại bằng chứng và khôi phục phản hồi hai trường khi có tiền tố Candidate rõ ràng và điều kiện không cần so sánh. Chọn phản hồi lỗi, các ứng viên âm của truy vấn còn GT âm, âm khó bị chấm dương và điều kiện bắt buộc nhìn thấy được có mã U hoặc Z. Chọn lại sau lượt 672 px cho lượt 896 px. Tối đa hai lượt tính cả retry cũ. Giữ phán quyết retry hợp lệ gần nhất, ghi mâu thuẫn để rà và bảo toàn nhãn chính thức.

Yêu cầu RTX PRO 6000, Qwen3-VL-32B-Instruct bản Kaggle 1, BF16 greedy, batch khởi đầu 12 và 6, tối đa 512 hoặc 768 token. Internet tắt, notebook riêng tư. Đặt `fallback_mode=false`, `train_eligible=false` và `valid_for_submission=false`. Model vượt 4B chỉ dùng nghiên cứu ngoại tuyến. Dành 240 giây trong mỗi phiên để xuất kết quả.

## Lệnh đã chạy

Từ gốc repo, chạy lệnh build trước khi push. Helper cục bộ kiểm tra quota và chặn push lại các notebook đã có biên nhận.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -u kaggle/external_source_retry.py build
.\.venv\Scripts\python.exe -B -X utf8 -u artifacts/kaggle/external-cir/source32-retry-v2/launch_retry.py
```

## Kết quả

Giờ Việt Nam. Số phản hồi sửa được và số cặp được chọn là kết quả xử lý trên CPU trước khi chạy GPU. Mỗi cặp có thể có nhiều phản hồi.

| Nhật ký Kaggle | Giờ tiếp nhận | Giới hạn | Cặp gốc | Phản hồi sửa được | Cặp lượt đầu |
| --- | --- | --- | ---: | ---: | ---: |
| [01](https://www.kaggle.com/code/thngtrnnhquc/external-cir-retry-32b-01/versions/1/log) | 20:08:30 | 137 phút | 1.904 | 321 | 1.423 |
| [02](https://www.kaggle.com/code/ducphuc16/external-cir-retry-32b-02/versions/1/log) | 20:11:05 | 158 phút | 2.200 | 313 | 1.694 |
| [03](https://www.kaggle.com/code/ducphuc16/external-cir-retry-32b-03/versions/1/log) | 20:11:05 | 158 phút | 2.199 | 270 | 1.619 |
| [04](https://www.kaggle.com/code/thienkimtranvan/external-cir-retry-32b-04/versions/1/log) | 20:11:04 | 155 phút | 2.243 | 366 | 1.699 |
| [05](https://www.kaggle.com/code/thienkimtranvan/external-cir-retry-32b-05/versions/1/log) | 20:11:05 | 155 phút | 2.248 | 327 | 1.648 |
| [06](https://www.kaggle.com/code/qgiaaa/external-cir-retry-32b-06/versions/1/log) | 20:16:26 | 345 phút | 3.048 | 541 | 2.302 |
| [07](https://www.kaggle.com/code/qgiaaa/external-cir-retry-32b-07/versions/1/log) | 20:16:27 | 345 phút | 3.045 | 502 | 2.293 |
| Tổng | | | 16.887 | 2.640 | 12.678 |

06–07 dùng ZIP gốc như 02–05. Gia còn 20,22 giờ GPU trước push. Lúc 20:16:53 cả bảy phiên ở trạng thái QUEUED. Mã từng ô và metadata kéo từ Kaggle khớp với cả bảy bản cục bộ. 113 kiểm thử CPU đạt.

Notebook 01 nhúng lịch sử đã kiểm tra. Kaggle trả HTTP 400 cho lần gửi đầu của 02–05, kiểm tra trạng thái trả 404. Các bản gửi lại dùng ZIP từ notebook gốc cùng chủ sở hữu, kiểm tra SHA-256 của ZIP và lịch sử trước khi chấm. Quota trước push của Thắng, Phúc, Kim lần lượt là 2,36 / 5,34 / 5,25 giờ.

## Bản sửa MERIT và phiên thay thế

Ngày 14/12, commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Theo yêu cầu của Thắng, chỉ thay phiên đã có trạng thái `CANCEL_ACKNOWLEDGED`. [Kế hoạch CPU và SHA-256](../../artifacts/kaggle/external-cir/source32-retry-merit/plan.json) lưu riêng với kế hoạch ban đầu. Có bản build cục bộ chưa đồng nghĩa với đã chạy trên Kaggle.

Bật `normalize_merit=true` cho bản thay thế. Khi phát lại một phản hồi lỗi, chỉ bỏ trường tham chiếu thừa ở điều kiện MERIT độc lập có bằng chứng Candidate tách biệt, không gắn ảnh và không yêu cầu so sánh hay giữ nguyên. Giữ văn bản gốc, ghi `ignored_reference_ids` và chạy lại bộ kiểm tra. Vẫn loại bằng chứng yếu và lỗi gắn sai Product ở điều kiện cần so sánh. Không thay đổi GT, HN hay cờ nghiên cứu. 115 kiểm thử CPU đạt.

| Notebook | Lượt đầu cũ | Lượt đầu sau sửa trên CPU | Phản hồi khôi phục thêm | Phiên Kaggle lúc 21:07:11–13 (UTC+7) |
| --- | ---: | ---: | ---: | --- |
| 01 | 1.423 | 1.393 | 398 | [v2 đã thay v1](https://www.kaggle.com/code/thngtrnnhquc/external-cir-retry-32b-01/versions/2/log), QUEUED |
| 02 | 1.694 | 1.667 | 517 | [v2 đã thay v1](https://www.kaggle.com/code/ducphuc16/external-cir-retry-32b-02/versions/2/log), RUNNING |
| 03 | 1.619 | 1.550 | 537 | [v2 đã thay v1](https://www.kaggle.com/code/ducphuc16/external-cir-retry-32b-03/versions/2/log), QUEUED |
| 04 | 1.699 | 1.652 | 559 | [v2 đã thay v1](https://www.kaggle.com/code/thienkimtranvan/external-cir-retry-32b-04/versions/2/log), QUEUED |
| 05 | 1.648 | 1.615 | 514 | [v2 đã thay v1](https://www.kaggle.com/code/thienkimtranvan/external-cir-retry-32b-05/versions/2/log), QUEUED |
| 06 | 2.302 | 2.235 | 714 | [v2 đã thay v1](https://www.kaggle.com/code/qgiaaa/external-cir-retry-32b-06/versions/2/log), QUEUED |
| 07 | 2.293 | 2.240 | 624 | [v2 đã thay v1](https://www.kaggle.com/code/qgiaaa/external-cir-retry-32b-07/versions/2/log), QUEUED |
| Tổng | 12.678 | 12.352 | 3.863 | 12.352 cặp dự kiến ở lượt đầu của 7 phiên v2 |

Kaggle xác nhận hủy 01 v1 trước khi nhận 01 v2 lúc 20:44:14. Quota trước khi gửi 2,36 giờ. Giữ giới hạn 137 phút và phần cứng yêu cầu như v1.

Kaggle xác nhận hủy 02 và 03 v1 lúc kiểm tra 20:48:27–28. Kaggle nhận hai bản v2 của Phúc lần lượt lúc 20:48:47 và 20:48:48. Quota trước khi gửi là 5,34 giờ, giới hạn 158 phút mỗi phiên. Hai bản này giảm tổng số cặp dự kiến ở lượt đầu từ 3.313 xuống 3.217. Đã kéo lại cả ba bản thay thế 01–03 và đối chiếu mã từng ô, cấu hình, nguồn dữ liệu và trạng thái riêng tư.

Kaggle xác nhận hủy 06 và 07 v1 lúc kiểm tra 20:53:14–15. Lượt này chỉ gọi `process` trong `replace.py` với hai notebook của Gia. Kaggle nhận 06 v2 lúc 20:53:36 và 07 v2 lúc 20:53:34. Quota trước khi gửi là 20,22 giờ, giới hạn 345 phút mỗi phiên. Đã kéo lại và đối chiếu mã từng ô, cấu hình, nguồn dữ liệu và trạng thái riêng tư của cả hai. Số cặp dự kiến ở lượt đầu giảm từ 4.595 xuống 4.475.

Kaggle xác nhận hủy 04 và 05 v1 lúc kiểm tra 21:06:09–10. Lượt này chỉ gọi `process` trong `replace.py` với hai notebook của Kim. Kaggle nhận 04 v2 lúc 21:06:30 và 05 v2 lúc 21:06:32. Quota trước khi gửi là 5,25 giờ, giới hạn 155 phút mỗi phiên. Tổng số cặp dự kiến ở lượt đầu của hai notebook giảm từ 3.347 xuống 3.267. Đã kéo lại và đối chiếu mã từng ô cùng cấu hình của cả hai. Kiểm tra lúc 21:07 xác nhận cả 7 biên nhận đều là v2, có `normalize_merit=true` và khớp SHA-256 của ZIP gốc.

### Kết quả phát lại CPU trên cả 7 phần

- Khôi phục thêm 2.018 phản hồi Source-ID và 1.845 Checklist. Bỏ 454 cặp khỏi lượt đầu, thêm 128 cặp theo quy tắc chọn lại, giảm ròng 326/12.678 (2,57%) trên cả 7 phiên. Một cặp có thể có nhiều phản hồi và vẫn cần retry do bất đồng với GT hoặc còn điều kiện chưa rõ. Mức giảm này không phải số giờ GPU đã tiết kiệm.
- Trước khi chạy GPU, số GT MERIT chấm dương tăng từ 83 lên 108 trên 940, số HN chấm âm tăng từ 134 lên 223 trên 450. HN bị chấm dương cũng tăng từ 34 lên 40. Mốc so sánh là bản Retry v2 đã sửa lỗi hai trường trên CPU. Chưa thể kết luận độ chính xác tăng.
- File notebook ban đầu trên đĩa khác SHA-256 trong kế hoạch. Bản kéo lại từ Kaggle có hash khớp biên bản kiểm tra sau push. Khi xác minh, dùng bản kéo đã khóa theo hash, kiểm tra lại mã triển khai và `run_id`. Chọn phiên thay thế theo biên nhận. Đã kiểm tra khóa của cả 7 phiên và ZIP gốc.

Lệnh cục bộ đã chạy từ gốc repo. Lệnh thứ hai dùng quota khi có phiên đủ điều kiện thay thế.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -u artifacts/kaggle/external-cir/source32-retry-merit/prepare.py
.\.venv\Scripts\python.exe -B -X utf8 -u artifacts/kaggle/external-cir/source32-retry-merit/replace.py replace-cancelled
```

### Kết quả đã xác minh của 02 v2

[Kaggle 02 v2](https://www.kaggle.com/code/ducphuc16/external-cir-retry-32b-02/versions/2/log) báo COMPLETE khi kiểm tra lúc 23:09:50 ngày 14/12 (UTC+7). Script `check_02.py` xác minh [ZIP](../../artifacts/kaggle/external-cir/source32-retry-merit/ducphuc16/external-cir-retry-32b-02/output/external-retry.zip) lúc 23:10:03. Đã đối chiếu SHA-256, mã phiên, lịch sử gốc, phát lại trên CPU và kiểm tra bảo toàn nhãn chính thức. [Thống kê](../../artifacts/kaggle/external-cir/source32-retry-merit/ducphuc16/external-cir-retry-32b-02/verified-output.json) gồm 260 truy vấn, 2.200 cặp duy nhất (1.886 train, 314 val). Hai script dùng riêng cho đợt này, `check_02.py` và `replace.py`, đã được dọn.

Thời gian đo được 8.293 giây (2 giờ 18 phút 13 giây), gồm 538 giây nạp model. NVIDIA RTX PRO 6000 Blackwell Server Edition, VRAM cấp phát đỉnh 74,44 GiB, dự trữ đỉnh 88,73 GiB. Không hết VRAM, không bỏ lượt, không cắt phản hồi. PyTorch đếm 33.357.390.064 tham số BF16, vượt ngân sách 4B. Chỉ dùng chấm ngoại tuyến, không fallback, không dùng để train hoặc nộp.

| Lượt | Thời gian | Phản hồi hợp lệ / đã chạy | Tỷ lệ |
| --- | ---: | ---: | ---: |
| 672 px | 3.413 giây | 1.416/1.667 | 84,9% |
| 896 px | 4.335 giây | 1.149/1.395 | 82,4% |

Phát lại cùng 2.200 cặp tại từng mốc. Với ảnh đúng (GT) và âm khó (HN), dùng phán quyết thị giác trước khi giữ nhãn gốc. Tính cả nhãn âm khó vào nhóm âm. Với 1.871 cặp chưa có nhãn, đếm đề xuất khác `uncertain`.

| Chỉ số | Source-ID v1 | Sau sửa CPU | Sau 672 px | Sau 896 px |
| --- | ---: | ---: | ---: | ---: |
| GT chấm dương / 272 | 42 | 51 | 75 | 75 |
| GT chấm âm / 272 | 84 | 110 | 139 | 142 |
| HN chấm âm / 57 | 10 | 28 | 48 | 46 |
| HN chấm dương / 57 | 2 | 3 | 4 | 5 |
| Đề xuất có nhãn / 1.871 | 263 | 284 | 481 | 480 |
| Cặp cần rà / 2.200 | 1.885 | 1.837 | 1.720 | 1.725 |

Trong 84 GT bị chấm âm ở v1, 19 chuyển sang dương (22,6%), 3 chuyển sang chưa rõ. Thêm 14 GT chưa rõ chuyển sang dương nhưng 80 GT chưa rõ chuyển sang âm. Các cặp được chọn có sử dụng GT và HN, không suy ra độ chính xác truy hồi từ các tỷ lệ này.

| Nguồn | GT dương v1 → CPU → 672 → 896 | GT dương cuối trên train | GT dương cuối trên val |
| --- | --- | ---: | ---: |
| FashionIQ | 37 → 37 → 58 → 58 | 45/60 | 13/17 |
| M-FashionIQ | 2 → 2 → 3 → 3 | 3/66 | 0/6 |
| MERIT | 3 → 12 → 14 → 14 | 10/97 | 4/26 |

Riêng MERIT, cả 57 HN đều thuộc nguồn này. Không GT nào trong 21 GT chấm âm ở v1 chuyển sang dương. Cả 11 GT dương tăng thêm đều từ nhóm chưa rõ. Sau hai lượt, 79/123 GT MERIT vẫn bị chấm âm.

So với 672 px, lượt 896 px đổi nhóm phán quyết của 9 GT giữa âm và chưa rõ. Hai HN từ âm chuyển sang dương và chưa rõ, mỗi nhóm một cặp. Một đề xuất âm chuyển sang chưa rõ. Không có thêm GT dương. Cần đối chiếu chi phí và lợi ích trên sáu phần còn lại trước khi quyết định giữ lượt 896 px.

Trong 480 đề xuất cuối có 232 dương, 214 âm và 34 âm khó. Có 92 đề xuất bị gắn cờ rà soát. Còn 1.391 cặp chưa rõ. Lý do rà soát phổ biến nhất trên toàn phần 02 là `anchor_unreliable` (1.359 cặp). Một cặp có thể có nhiều lý do.

### Tổng hợp bảy phiên v2 đã xác minh ngày 15/12

Kaggle báo COMPLETE cho cả bảy phiên khi kiểm tra lúc 07:12. Đã chạy `.\.venv\Scripts\python.exe -B -X utf8 -u kaggle/external_source_retry.py verify` trên 7 ZIP phiên bản 2. Toàn bộ SHA-256, lịch sử và kết quả phát lại đều khớp. [Thống kê từng phần](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-08db15a9f4/v2-stats.json) gồm 16.887 cặp của 1.995 truy vấn.

- 672 px có 10.575/12.352 phản hồi hợp lệ. 896 px có 8.698/10.433. Cả 22.785 lượt đều đã chạy, không bỏ lượt hay hết VRAM.
- Cả bảy phiên dùng NVIDIA RTX PRO 6000 Blackwell Server Edition, 33.357.390.064 tham số. Tổng thời gian cộng dồn 62.861 giây, gồm cả các phiên chạy song song. VRAM cấp phát đỉnh 76,58 GiB và dự trữ đỉnh 90,46 GiB.
- Trong 687 GT chấm âm ở v1, có 128 chuyển dương (18,63%), 22 chuyển chưa rõ, 537 vẫn âm. Tổng GT chấm âm tăng từ 687 lên 1.091, trong khi GT chưa rõ giảm từ 1.047 xuống 385.

| Phán quyết | v1 | CPU trước retry | Sau 672 px | Sau 896 px |
| --- | ---: | ---: | ---: | ---: |
| GT dương / 2.090 | 356 | 429 | 609 | 614 |
| GT âm / 2.090 | 687 | 879 | 1.080 | 1.091 |
| Âm khó chấm âm / 450 | 89 | 223 | 343 | 356 |
| Âm khó chấm dương / 450 | 12 | 40 | 26 | 27 |

Lượt 896 px tăng ròng 5 GT dương, tất cả ở MERIT (129 lên 134). FashionIQ giữ nguyên 432/620 và M-FashionIQ giữ nguyên 48/530. Số âm khó được chấm âm tăng 13, số dương giả tăng 1. Xem [phân tích màu MERIT v3 trên cả bảy phần](2026-12-15-merit-color-cpu-v3-all.md#merit-v3-trên-cả-bảy-phần) để đối chiếu riêng tác động của quy tắc CPU.

## Pilot checklist trên 100 truy vấn ngoài

Ngày 14/12, nhóm chuẩn bị Qwen 32B với checklist và tối đa hai lượt chấm lại trên 850 cặp từ 100 truy vấn FashionIQ, M-FashionIQ và MERIT. Số liệu trong ghi chép pilot lấy từ lượt Direct trước đó. Phiên pilot chưa có kết quả xác minh. [Log Kaggle](https://www.kaggle.com/code/qgiaaa/external-cir-checklist-32b-rtx/versions/1/log)
