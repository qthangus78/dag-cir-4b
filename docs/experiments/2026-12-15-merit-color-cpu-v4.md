# 2026-12-15 — MERIT v4, kiểm tra màu bằng CIELAB và bằng chứng v2

> Nhật ký lịch sử. Mã và test riêng cho thử nghiệm màu MERIT đã được gỡ. Các lệnh dưới đây ghi lại phiên chạy cũ.

Codex chạy theo yêu cầu của Thắng. Commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Kiểm tra liệu màu đo từ ảnh có giúp xác nhận thêm ảnh đúng (GT) mà vẫn giữ được ảnh âm khó (HN) hay không.

**Kết luận.** Chưa đủ căn cứ thay v3. Biến thể đồng thuận xác nhận 137/940 GT, tăng ròng 1 GT so với v3. Cùng 27/450 HN bị chấm dương nhưng một HN chuyển từ âm sang chưa rõ. Trên val, v3 và biến thể đồng thuận cùng xác nhận 34/205 GT và chấm dương sai 2/72 HN. Biến thể đồng thuận được bổ sung sau khi xem lỗi của lần chạy đầu.

## Dữ liệu và giới hạn

- Dùng đủ 845 truy vấn MERIT của [bảy phần v2](2026-12-14-external-retry-32b.md), gồm 940 cặp GT và 450 cặp HN. Train có 735 GT và 378 HN, val có 205 GT và 72 HN. Bỏ qua các cặp chưa có nhãn. Không dùng PinPoint.
- Đối chiếu mã băm của ZIP v2, mã phiên, nhãn gốc, ID cặp và [output v3](2026-12-15-merit-color-cpu-v3-all.md). Đọc ảnh từ bốn tệp `source32-v1/<chủ phiên>/inputs/review_images.zip` cục bộ. Kiểm tra SHA-256 trước khi xử lý ảnh. Nhãn GT/HN chỉ dùng để xác định mẫu và tính thống kê.
- Thí nghiệm chỉ xét điều kiện bắt buộc, nhìn thấy được, yêu cầu giữ cùng màu và chỉ rõ ảnh tham chiếu. Không can thiệp điều kiện bổ sung, yêu cầu đổi màu hay giữ sắc độ chính xác. Chỉ thử chuyển F sang P trong các cặp âm có thể tái lập phán quyết từ bằng chứng v2. Nếu bộ đo trả U thì giữ nguyên phán quyết v2. U của bộ đo khác với nhãn chưa rõ của cả cặp.
- Các nhánh v4 đều xuất phát từ v2. V3 là đối chứng riêng. Số liệu đo trên các cặp được chọn, không đo mAP hay Recall, không ước lượng độ chính xác riêng của bộ nhận diện màu vì thiếu nhãn màu độc lập.
- Không huấn luyện, không dùng GPU hoặc API, không dựng index. Không thêm tham số neural. Bằng chứng văn bản lấy từ model 32B ngoại tuyến. Toàn bộ cặp giữ `train_eligible=false`, `valid_for_submission=false`, `fallback_mode=false`. Không sửa nhãn chính thức.

## Phương pháp và lệnh chạy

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

## Kết quả đo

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

## Các trường hợp đáng chú ý

- `merit:train:294` có ΔE00 ≈ 3,00 dù mô tả ứng viên ghi “not pink”. Bản ban đầu coi văn bản nhiều màu là chưa rõ và dựa vào ảnh nên chấm dương sai. Bản đồng thuận giữ âm. Đổi lại, nó bỏ qua một GT tại `merit:test:30` do mô tả kem và trắng ngà không cho một tên màu duy nhất.
- So với v3, bản đồng thuận xác nhận thêm `merit:test:66` (xanh, ΔE00 ≈ 8,05) và `merit:train:397` (hồng, ΔE00 ≈ 12,58) nhưng mất `merit:test:60` vì viền ảnh ứng viên quá phức tạp. Một GT khác là `merit:train:117` chuyển từ âm sang chưa rõ.
- HN `merit:train:147` chuyển từ âm sang chưa rõ dù hai mô tả cùng nói màu tím. Cần rà tiếp khả năng tách màu chính và họa tiết.

Ưu tiên kiểm tra vùng sản phẩm trên ảnh có viền phức tạp và đánh giá trên mẫu mới trước khi thay đổi quy tắc. Không dùng biến thể thăm dò làm bằng chứng cải thiện độc lập vì đã xem các lỗi của mẫu này.
