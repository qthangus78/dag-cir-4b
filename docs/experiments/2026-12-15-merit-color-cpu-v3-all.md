# 14–15/12/2026 — Kiểm tra màu MERIT trên CPU

## MERIT v3 trên phần 02

> Nhật ký lịch sử. Mã và test riêng cho thử nghiệm màu MERIT đã được gỡ. Các lệnh dưới đây ghi lại phiên chạy cũ.

Codex chạy theo yêu cầu của Thắng. Kaggle nhận [phiên 1](https://www.kaggle.com/code/thngtrnnhquc/merit-color-cpu-v3-58fccc364c/versions/1/log) lúc 23:57 ngày 14/12. Đã kiểm tra output lúc 00:04 ngày 15/12, giờ Việt Nam. Commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi.

### Phạm vi

Kiểm tra xem có thể dùng lại mô tả màu để sửa phán quyết âm sai mà vẫn giữ các ảnh âm khó hay không. Dữ liệu gồm 111 truy vấn và 948 cặp MERIT của [02 v2](2026-12-14-external-retry-32b.md), gồm 829 cặp train và 119 cặp val. Không dùng ảnh mới hoặc chạy lại model. Không áp dụng cho M-FashionIQ.

Quy tắc chỉ xét điều kiện bắt buộc giữ cùng màu, đúng số ảnh tham chiếu. Chỉ chuyển F sang P khi cả hai trường mô tả có đúng một màu chuẩn hóa trùng nhau, mẫu câu được nhận diện và không có mâu thuẫn. Giữ các điều kiện khác và tính lại phán quyết. Nhãn gốc chỉ dùng để đối chiếu sau khi chấm. Giữ nguyên file v2.

### Cách chạy và xác minh

Bộ dựng gọi `add_input` để phát lại ZIP gốc và `build` để đóng gói bằng chứng. [Kế hoạch và mã băm](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-58fccc364c/plan.json) khóa phiên, đầu vào và kết quả dự kiến. Lệnh tương đương từ gốc repo với cấu hình Kaggle của chủ phiên.

```powershell
kaggle kernels push -p artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-58fccc364c/kernel --timeout 900
```

Kaggle CPU, Internet tắt, không dùng GPU, 0 tham số neural bổ sung. Log ghi 0,077 giây cho đoạn xử lý và ghi file, không tính khởi động. Không dựng index. [Output Kaggle](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-58fccc364c/output/merit-v3.json) khớp toàn bộ kết quả cục bộ và SHA-256 trong log `b0dfe3cb03a2c357d9b963a3b8f333083eca7851fa2ca5d28c21a05699007fd4`. Cả 948 cặp đều có `fallback_mode=false`, `train_eligible=false`, `valid_for_submission=false`. Đây là kết quả kiểm tra bằng chứng ngoại tuyến từ model 32B.

### Kết quả đo

| Chỉ tiêu | v2 | CPU v3 |
| --- | ---: | ---: |
| GT chấm dương trên train | 10/97 | 11/97 |
| GT chấm dương trên val | 4/26 | 5/26 |
| GT chấm dương tổng | 14/123 | 16/123 |
| GT chấm âm | 79 | 77 |
| GT chưa rõ | 30 | 30 |
| Âm khó chấm âm / dương / chưa rõ | 46 / 5 / 6 | 46 / 5 / 6 |

Trong 14 GT chỉ vướng so sánh màu, 10 có mô tả ngoài phạm vi quy tắc hoặc mơ hồ, 2 có mâu thuẫn hoặc vấn đề tham chiếu và 2 được sửa. Cả hai đổi từ `hard_negative` sang `positive`. Ở `merit:test:60` (val), dép và ba lô đều hồng. Ở `merit:train:54`, dép và quần đều xám. Một truy vấn chuyển từ `conflict` sang `medium`, một sang `high`. Hai cặp vẫn có cờ cần rà. Không thay đổi phán quyết của 768 cặp chưa có nhãn.

Hai ví dụ đã được xem trước khi xây dựng quy tắc. Đây là kiểm tra trên mẫu phát triển, chưa đo khả năng tổng quát hóa hoặc điểm truy hồi. [Đối chiếu ngày 15/12](#merit-v3-trên-cả-bảy-phần) trên sáu phần còn lại không ghi nhận thay đổi nào trên 817 GT và 393 âm khó.

## MERIT v3 trên cả bảy phần

Chạy ngày 15/12/2026.

> Nhật ký lịch sử. Mã và test riêng cho thử nghiệm màu MERIT đã được gỡ. Các lệnh dưới đây ghi lại phiên chạy cũ.

Codex chạy theo yêu cầu của Thắng trên commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Câu hỏi chính là hai trường hợp sửa được ở [phần 02](#merit-v3-trên-phần-02) có lặp lại trên sáu phần còn lại khi giữ nguyên quy tắc hay không.

**Kết luận.** Trên sáu phần mới, không có GT hay âm khó nào đổi phán quyết. Cả hai GT được sửa trên toàn bộ tập đều là ví dụ đã xem khi thiết kế quy tắc. Chưa có bằng chứng cho thấy v3 cải thiện khả năng xác nhận GT trên mẫu mới.

### Phạm vi và cách chạy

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

### Kết quả đo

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

### Rủi ro khi nới tiêu chí màu

Từ v2, đếm các cặp âm có ít nhất một so sánh màu bắt buộc bị đánh F. Trong nhóm đó, thử đổi riêng các F này thành P rồi chạy lại `verdict`, giữ mọi điều kiện khác. Đây là mô phỏng cục bộ, tách khỏi kết quả Kaggle. [CSV 437 cặp](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-08db15a9f4/color-review.csv) lưu bằng chứng và kết quả giả định.

| Nhóm âm v2 | Có lỗi so sánh màu | Chuyển dương nếu bỏ lỗi | Chuyển chưa rõ | Vẫn âm |
| --- | ---: | ---: | ---: | ---: |
| 607 GT | 260 | 94 | 57 | 109 |
| 356 âm khó | 177 | 84 | 28 | 65 |

Riêng phần 02, tái hiện 36/79 GT âm có lỗi so sánh màu. Trong 15 âm khó chỉ có F về màu, 14 sẽ chuyển dương và 1 vẫn còn điều kiện chưa rõ. Trên toàn bộ tập, nếu bỏ lỗi so sánh màu thì số âm khó chấm dương tăng từ 27 lên 111/450 (24,67%). Trong 94 GT có thể chuyển dương, v3 sửa 2, bỏ qua 80 vì mô tả mơ hồ hoặc ngoài mẫu và 12 vì xung đột hoặc tham chiếu.

Có 32 truy vấn mà cả GT lẫn ít nhất một âm khó sẽ chuyển dương trong mô phỏng. Ở `merit:train:16406`, cả hai bàn đều được mô tả là nâu, cùng kiểu bàn có bánh xe và có hai kệ. Mô tả hiện có chưa đủ để tách GT khỏi âm khó bằng tên màu.

### Hướng tiếp theo

Ưu tiên thử trích riêng màu chính, màu chi tiết, sắc độ và khả năng quan sát trên từng ảnh, gắn đúng chỉ số tham chiếu. Chỉ so sánh trường được yêu cầu, giữ U nếu thiếu bằng chứng. Kiểm tra điều kiện bổ sung của ứng viên riêng. Theo dõi đồng thời GT được khôi phục và âm khó mới bị chấm dương trên mẫu chưa dùng thiết kế. Giữ nguyên v2 và v3 để đối chứng.

## MERIT v4 với CIELAB

Chạy ngày 15/12/2026.

> Nhật ký lịch sử. Mã và test riêng cho thử nghiệm màu MERIT đã được gỡ. Các lệnh dưới đây ghi lại phiên chạy cũ.

Codex chạy theo yêu cầu của Thắng. Commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Kiểm tra liệu màu đo từ ảnh có giúp xác nhận thêm ảnh đúng (GT) mà vẫn giữ được ảnh âm khó (HN) hay không.

**Kết luận.** Chưa đủ căn cứ thay v3. Biến thể đồng thuận xác nhận 137/940 GT, tăng ròng 1 GT so với v3. Cùng 27/450 HN bị chấm dương nhưng một HN chuyển từ âm sang chưa rõ. Trên val, v3 và biến thể đồng thuận cùng xác nhận 34/205 GT và chấm dương sai 2/72 HN. Biến thể đồng thuận được bổ sung sau khi xem lỗi của lần chạy đầu.

### Dữ liệu và giới hạn

- Dùng đủ 845 truy vấn MERIT của [bảy phần v2](2026-12-14-external-retry-32b.md), gồm 940 cặp GT và 450 cặp HN. Train có 735 GT và 378 HN, val có 205 GT và 72 HN. Bỏ qua các cặp chưa có nhãn. Không dùng PinPoint.
- Đối chiếu mã băm của ZIP v2, mã phiên, nhãn gốc, ID cặp và [output v3](#merit-v3-trên-cả-bảy-phần). Đọc ảnh từ bốn tệp `source32-v1/<chủ phiên>/inputs/review_images.zip` cục bộ. Kiểm tra SHA-256 trước khi xử lý ảnh. Nhãn GT/HN chỉ dùng để xác định mẫu và tính thống kê.
- Thí nghiệm chỉ xét điều kiện bắt buộc, nhìn thấy được, yêu cầu giữ cùng màu và chỉ rõ ảnh tham chiếu. Không can thiệp điều kiện bổ sung, yêu cầu đổi màu hay giữ sắc độ chính xác. Chỉ thử chuyển F sang P trong các cặp âm có thể tái lập phán quyết từ bằng chứng v2. Nếu bộ đo trả U thì giữ nguyên phán quyết v2. U của bộ đo khác với nhãn chưa rõ của cả cặp.
- Các nhánh v4 đều xuất phát từ v2. V3 là đối chứng riêng. Số liệu đo trên các cặp được chọn, không đo mAP hay Recall, không ước lượng độ chính xác riêng của bộ nhận diện màu vì thiếu nhãn màu độc lập.
- Không huấn luyện, không dùng GPU hoặc API, không dựng index. Không thêm tham số neural. Bằng chứng văn bản lấy từ model 32B ngoại tuyến. Toàn bộ cặp giữ `train_eligible=false`, `valid_for_submission=false`, `fallback_mode=false`. Không sửa nhãn chính thức.

### Phương pháp và lệnh chạy

Thông số cố định trước lần chạy đầu, không dò ngưỡng trên val. Mã đo màu và mã đối chiếu dùng CPU AMD Ryzen 7 7435HS, từng ảnh một. Python 3.13.5, NumPy 2.5.4, SciPy 1.18.1, Pillow 13.0.0. Đọc sRGB 8 bit, tính Lab bằng float64. Không đo RAM đỉnh hay độ trễ truy hồi.

1. **v4.1** thu ảnh về cạnh tối đa 128 px, chuyển sRGB sang CIELAB D65. Ước lượng nền từ viền và loại vùng nền nối với viền. Gom màu theo ô Lab, tìm cụm đông nhất rồi cập nhật tâm hai lượt. Bỏ qua khi viền quá phức tạp, diện tích bất thường hoặc cụm chiếm dưới 28% phần giữ lại. So màu chủ đạo bằng CIEDE2000. Nếu ΔE00 ≤ 6 thì trả P, nếu ≥ 25 thì F, còn lại U. Kiểm thử dùng các cặp chuẩn 1, 7 và 11 của [Sharma, Wu và Dalal](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/).
2. **v4.2** kiểm tra đúng chỉ số tham chiếu trong văn bản và loại trường hợp có xung đột. Chuẩn hóa grey thành gray. Nếu hai mô tả cho cùng một tên màu thì chấp nhận ΔE00 ≤ 16. Bản kết hợp ban đầu (`fused`) dùng kết quả ảnh khi văn bản chưa rõ. Bản thăm dò (`agree`) chỉ chấp nhận khi hai bên cùng nêu một màu, không phát hiện phủ định màu đó và ảnh đủ gần theo ngưỡng 16.
3. **v4.3** tính lại phán quyết với các điều kiện còn lại giữ nguyên. Gộp `negative` và `hard_negative` vào âm. Đánh giá riêng GT, HN, train, val và sáu phần ngoài 02.

Khi tái lập cần khôi phục hoặc đóng gói lại bốn ZIP ảnh của `source32-v1` đã dọn ngày 15/12 theo [ghi chú tái lập](2026-12-14-external-cir.md#tái-lập). Lệnh thứ nhất chạy hai lần, lần sau có thêm biến thể đồng thuận và CSV. Bản đã chạy tái hiện cả hai biến thể ban đầu.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -u kaggle/merit_color_v4.py
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_merit_color*.py' -v
```

- Lần đầu lúc 08:03 giờ Việt Nam, [79a4cc455bc1](../../artifacts/kaggle/external-cir/merit-color-cpu-v4/79a4cc455bc1/summary.json), 44,58 giây.
- Lần sau lúc 08:19, [8966a1e40e10](../../artifacts/kaggle/external-cir/merit-color-cpu-v4/8966a1e40e10/summary.json), 44,03 giây. Đối chiếu đặc trưng ảnh và từng dòng kết quả, toàn bộ phán quyết cũ giữ nguyên. Cả 9 kiểm thử v3 và v4 đều đạt.
- [Bảng 1.390 cặp](../../artifacts/kaggle/external-cir/merit-color-cpu-v4/8966a1e40e10/review.csv), [bằng chứng từng điều kiện](../../artifacts/kaggle/external-cir/merit-color-cpu-v4/8966a1e40e10/pairs.jsonl) và [đặc trưng màu theo SHA-256 ảnh](../../artifacts/kaggle/external-cir/merit-color-cpu-v4/8966a1e40e10/features.json). Cột `image`, `fused`, `agree` là phán quyết cả cặp. Các cột `color_*` mô tả riêng phép so sánh màu. Ô trống không đồng nghĩa với FAIL.

### Kết quả đo

| Phương pháp | GT dương | GT âm | GT chưa rõ | HN âm | HN dương sai | HN chưa rõ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | 134 | 607 | 199 | 356 | 27 | 67 |
| V3 | 136 | 605 | 199 | 356 | 27 | 67 |
| V4.1 chỉ ảnh | 135 | 605 | 200 | 355 | 28 | 67 |
| V4.2 kết hợp ban đầu | 138 | 602 | 200 | 354 | 28 | 68 |
| V4.2 đồng thuận, thăm dò | 137 | 603 | 200 | 355 | 27 | 68 |

| Phạm vi | GT dương v2 → v3 → đồng thuận | HN dương sai v2 → v3 → đồng thuận |
| --- | ---: | ---: |
| Train | 101 → 102 → 103 / 735 | 25 → 25 → 25 / 378 |
| Val | 33 → 34 → 34 / 205 | 2 → 2 → 2 / 72 |
| Sáu phần ngoài 02 | 120 → 120 → 122 / 817 | 22 → 22 → 22 / 393 |

**Độ phủ.** Có 394 truy vấn với 697 cặp yêu cầu so màu. Đo được cả hai phía ở 287/697 cặp (41,18%). Trong 1.037 ảnh duy nhất, 655 ảnh có màu chủ đạo được chấp nhận, 304 ảnh có viền phức tạp, 63 ảnh có màu phân tán, 15 ảnh có vùng giữ lại bất thường. Đây là thống kê về điều kiện chấp nhận của thuật toán, chưa kiểm chứng độ đúng của vùng sản phẩm.

Trong 437 cặp có so sánh màu bị đánh F ở v2, chỉ 172 cặp đo được cả hai phía. Trong số đó 124 cặp có văn bản chưa xác định được màu, 34 cùng tên màu và 14 khác tên. Biến thể đồng thuận cho P ở 5/260 điều kiện GT và 1/177 điều kiện HN. Sau khi xét các điều kiện còn lại, 3 GT chuyển dương, một GT và một HN chuyển chưa rõ. Không có HN mới chuyển dương.

### Các trường hợp đáng chú ý

- `merit:train:294` có ΔE00 ≈ 3,00 dù mô tả ứng viên ghi “not pink”. Bản ban đầu coi văn bản nhiều màu là chưa rõ và dựa vào ảnh nên chấm dương sai. Bản đồng thuận giữ âm. Đổi lại, nó bỏ qua một GT tại `merit:test:30` do mô tả kem và trắng ngà không cho một tên màu duy nhất.
- So với v3, bản đồng thuận xác nhận thêm `merit:test:66` (xanh, ΔE00 ≈ 8,05) và `merit:train:397` (hồng, ΔE00 ≈ 12,58) nhưng mất `merit:test:60` vì viền ảnh ứng viên quá phức tạp. Một GT khác là `merit:train:117` chuyển từ âm sang chưa rõ.
- HN `merit:train:147` chuyển từ âm sang chưa rõ dù hai mô tả cùng nói màu tím. Cần rà tiếp khả năng tách màu chính và họa tiết.

Ưu tiên kiểm tra vùng sản phẩm trên ảnh có viền phức tạp và đánh giá trên mẫu mới trước khi thay đổi quy tắc. Không dùng biến thể thăm dò làm bằng chứng cải thiện độc lập vì đã xem các lỗi của mẫu này.
