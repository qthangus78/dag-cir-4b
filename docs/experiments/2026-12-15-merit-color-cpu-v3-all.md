# 2026-12-15 — Kiểm tra màu MERIT v3 trên cả bảy phần

> Nhật ký lịch sử. Mã và test riêng cho thử nghiệm màu MERIT đã được gỡ. Các lệnh dưới đây ghi lại phiên chạy cũ.

Codex chạy theo yêu cầu của Thắng trên commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Câu hỏi chính là hai trường hợp sửa được ở [phần 02](2026-12-14-merit-color-cpu-v3.md) có lặp lại trên sáu phần còn lại khi giữ nguyên quy tắc hay không.

**Kết luận.** Trên sáu phần mới, không có GT hay âm khó nào đổi phán quyết. Cả hai GT được sửa trên toàn bộ tập đều là ví dụ đã xem khi thiết kế quy tắc. Chưa có bằng chứng cho thấy v3 cải thiện khả năng xác nhận GT trên mẫu mới.

## Phạm vi và cách chạy

Lúc 07:12 giờ Việt Nam, Kaggle báo cả bảy phiên [retry v2](2026-12-14-external-retry-32b.md) đã hoàn tất. Đã tải các ZIP đúng phiên bản 2, đối chiếu SHA-256, phát lại từ lịch sử gốc và kiểm tra nhãn neo. Bộ dựng chỉ lấy các dòng MERIT. Các phần không trùng ID cặp hay truy vấn. Tổng cộng có 845 truy vấn, 7.217 cặp, gồm 6.282 train và 935 val. Không dùng PinPoint.

Quy tắc v3 đọc lại mô tả từ v2. Chỉ xét lỗi F khi điều kiện bắt buộc giữ cùng màu khớp ảnh tham chiếu. Chỉ chuyển F sang P khi hai mô tả cho đúng một màu chuẩn hóa trùng nhau, không có xung đột và khớp mẫu câu. Các điều kiện khác giữ nguyên. Nếu v3 không đọc được màu, nó giữ phán quyết cũ, kể cả F. Phiên này chưa nhận diện thuộc tính từ ảnh hay phân biệt đầy đủ cùng nhóm màu và cùng sắc độ.

Đã chạy từ thư mục gốc với hồ sơ Kaggle của chủ phiên. Lần gửi đầu trả HTTP 400. Sau khi kiểm tra chưa có phiên trên Kaggle, đổi cách nén đầu vào từ zlib sang LZMA, giảm notebook từ 1.066.649 xuống 819.017 byte. Giữ nguyên SHA-256 dữ liệu giải nén, bốn module và kết quả dự kiến. Lệnh kiểm tra, lệnh gửi thành công và lệnh tải output tương đương như sau.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p test_merit_color_cpu.py -v
.\.venv\Scripts\python.exe -B -X utf8 -u kaggle/external_source_retry.py verify
$run = 'artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-08db15a9f4'
kaggle kernels push -p "$run/kernel" --timeout 900
kaggle kernels output thngtrnnhquc/merit-color-cpu-v3-08db15a9f4/1 -p "$run/output" --file-pattern '^merit-v3\.json$'
```

[Kaggle CPU phiên 1](https://www.kaggle.com/code/thngtrnnhquc/merit-color-cpu-v3-08db15a9f4/versions/1/log) nhận lúc 07:14:52, xác minh lúc 07:15:59. Notebook riêng tư, tắt Internet, GPU và TPU. Thời gian tính và ghi file 0,636 giây, chưa tính khởi động. Không dựng index, không thêm tham số neural. Không đo RAM đỉnh hay độ trễ truy hồi. [Kế hoạch](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-08db15a9f4/plan.json) và [output](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-08db15a9f4/output/merit-v3.json) khớp bản cục bộ và SHA-256 trong log `bf75db96942e7b3009c2a5ce4cccaee1caddcb0f0eed68bdbd913100b5c2f09d`. Cả 7.217 cặp có `fallback_mode=false`, `train_eligible=false` và `valid_for_submission=false`. Bằng chứng từ model 32B chỉ dùng nghiên cứu ngoại tuyến. Không đổi nhãn chính thức.

## Kết quả đo

Đếm phán quyết thị giác, gộp `hard_negative` vào âm. Các con số dưới đây mô tả tập cặp đã chọn, không phải mAP hay Recall của hệ truy hồi.

| Nhóm | Tổng | Dương v2 → v3 | Âm v2 → v3 | Chưa rõ v2 → v3 |
| --- | ---: | ---: | ---: | ---: |
| GT train | 735 | 101 → 102 | 478 → 477 | 156 → 156 |
| GT val | 205 | 33 → 34 | 129 → 128 | 43 → 43 |
| GT tổng | 940 | 134 → 136 | 607 → 605 | 199 → 199 |
| Âm khó | 450 | 27 → 27 | 356 → 356 | 67 → 67 |
| Chưa có nhãn | 5.827 | 117 → 117 | 4.994 → 4.993 | 716 → 717 |

Tỷ lệ xác nhận GT tăng từ 14,26% lên 14,47%, tức 0,21 điểm phần trăm. Tỷ lệ dương giả trên âm khó vẫn là 27/450 (6,00%). Trên 734 truy vấn của sáu phần ngoài 02, cả 120/817 GT chấm dương và 22/393 âm khó chấm dương đều giữ nguyên. Không coi sáu phần này là tập kiểm thử độc lập của hệ truy hồi.

Trong 2.553 điều kiện màu được v3 rà, 1.638 có mô tả mơ hồ hoặc ngoài mẫu câu, 864 có xung đột hoặc vấn đề tham chiếu, 47 khác màu và 4 trùng màu. Chỉ 3 cặp đổi phán quyết.

- Phần 02 có hai GT chuyển âm sang dương ở `merit:test:60` (hồng) và `merit:train:54` (xám).
- Phần 07 có một cặp chưa gán nhãn ở `merit:train:6294` chuyển âm sang chưa rõ. Áo và ghế cùng xám, nhưng không xác minh được thiết kế lưới.
- Phần 01 có một cặp chưa gán nhãn ở `merit:train:297420` cùng màu cam nhưng vẫn âm vì sai hình dáng và họa tiết.

## Rủi ro khi nới tiêu chí màu

Từ v2, đếm các cặp âm có ít nhất một so sánh màu bắt buộc bị đánh F. Trong nhóm đó, thử đổi riêng các F này thành P rồi chạy lại `verdict`, giữ mọi điều kiện khác. Đây là mô phỏng cục bộ, tách khỏi kết quả Kaggle. [CSV 437 cặp](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-08db15a9f4/color-review.csv) lưu bằng chứng và kết quả giả định.

| Nhóm âm v2 | Có lỗi so sánh màu | Chuyển dương nếu bỏ lỗi | Chuyển chưa rõ | Vẫn âm |
| --- | ---: | ---: | ---: | ---: |
| 607 GT | 260 | 94 | 57 | 109 |
| 356 âm khó | 177 | 84 | 28 | 65 |

Riêng phần 02, tái hiện 36/79 GT âm có lỗi so sánh màu. Trong 15 âm khó chỉ có F về màu, 14 sẽ chuyển dương và 1 vẫn còn điều kiện chưa rõ. Trên toàn bộ tập, nếu bỏ lỗi so sánh màu thì số âm khó chấm dương tăng từ 27 lên 111/450 (24,67%). Trong 94 GT có thể chuyển dương, v3 sửa 2, bỏ qua 80 vì mô tả mơ hồ hoặc ngoài mẫu và 12 vì xung đột hoặc tham chiếu.

Có 32 truy vấn mà cả GT lẫn ít nhất một âm khó sẽ chuyển dương trong mô phỏng. Ở `merit:train:16406`, cả hai bàn đều được mô tả là nâu, cùng kiểu bàn có bánh xe và có hai kệ. Mô tả hiện có chưa đủ để tách GT khỏi âm khó bằng tên màu.

## Hướng tiếp theo

Ưu tiên thử trích riêng màu chính, màu chi tiết, sắc độ và khả năng quan sát trên từng ảnh, gắn đúng chỉ số tham chiếu. Chỉ so sánh trường được yêu cầu, giữ U nếu thiếu bằng chứng. Kiểm tra điều kiện bổ sung của ứng viên riêng. Theo dõi đồng thời GT được khôi phục và âm khó mới bị chấm dương trên mẫu chưa dùng thiết kế. Giữ nguyên v2 và v3 để đối chứng.
