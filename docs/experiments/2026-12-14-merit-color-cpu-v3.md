# 2026-12-14 — Rà soát màu MERIT trên CPU, phần 02

> Nhật ký lịch sử. Mã và test riêng cho thử nghiệm màu MERIT đã được gỡ. Các lệnh dưới đây ghi lại phiên chạy cũ.

Codex chạy theo yêu cầu của Thắng. Kaggle nhận [phiên 1](https://www.kaggle.com/code/thngtrnnhquc/merit-color-cpu-v3-58fccc364c/versions/1/log) lúc 23:57 ngày 14/12. Đã kiểm tra output lúc 00:04 ngày 15/12, giờ Việt Nam. Commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi.

## Phạm vi

Kiểm tra xem có thể dùng lại mô tả màu để sửa phán quyết âm sai mà vẫn giữ các ảnh âm khó hay không. Dữ liệu gồm 111 truy vấn và 948 cặp MERIT của [02 v2](2026-12-14-external-retry-32b.md), gồm 829 cặp train và 119 cặp val. Không dùng ảnh mới hoặc chạy lại model. Không áp dụng cho M-FashionIQ.

Quy tắc chỉ xét điều kiện bắt buộc giữ cùng màu, đúng số ảnh tham chiếu. Chỉ chuyển F sang P khi cả hai trường mô tả có đúng một màu chuẩn hóa trùng nhau, mẫu câu được nhận diện và không có mâu thuẫn. Giữ các điều kiện khác và tính lại phán quyết. Nhãn gốc chỉ dùng để đối chiếu sau khi chấm. Giữ nguyên file v2.

## Cách chạy và xác minh

Bộ dựng gọi `add_input` để phát lại ZIP gốc và `build` để đóng gói bằng chứng. [Kế hoạch và mã băm](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-58fccc364c/plan.json) khóa phiên, đầu vào và kết quả dự kiến. Lệnh tương đương từ gốc repo với cấu hình Kaggle của chủ phiên.

```powershell
kaggle kernels push -p artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-58fccc364c/kernel --timeout 900
```

Kaggle CPU, Internet tắt, không dùng GPU, 0 tham số neural bổ sung. Log ghi 0,077 giây cho đoạn xử lý và ghi file, không tính khởi động. Không dựng index. [Output Kaggle](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-58fccc364c/output/merit-v3.json) khớp toàn bộ kết quả cục bộ và SHA-256 trong log `b0dfe3cb03a2c357d9b963a3b8f333083eca7851fa2ca5d28c21a05699007fd4`. Cả 948 cặp đều có `fallback_mode=false`, `train_eligible=false`, `valid_for_submission=false`. Đây là kết quả kiểm tra bằng chứng ngoại tuyến từ model 32B.

## Kết quả đo

| Chỉ tiêu | v2 | CPU v3 |
| --- | ---: | ---: |
| GT chấm dương trên train | 10/97 | 11/97 |
| GT chấm dương trên val | 4/26 | 5/26 |
| GT chấm dương tổng | 14/123 | 16/123 |
| GT chấm âm | 79 | 77 |
| GT chưa rõ | 30 | 30 |
| Âm khó chấm âm / dương / chưa rõ | 46 / 5 / 6 | 46 / 5 / 6 |

Trong 14 GT chỉ vướng so sánh màu, 10 có mô tả ngoài phạm vi quy tắc hoặc mơ hồ, 2 có mâu thuẫn hoặc vấn đề tham chiếu và 2 được sửa. Cả hai đổi từ `hard_negative` sang `positive`. Ở `merit:test:60` (val), dép và ba lô đều hồng. Ở `merit:train:54`, dép và quần đều xám. Một truy vấn chuyển từ `conflict` sang `medium`, một sang `high`. Hai cặp vẫn có cờ cần rà. Không thay đổi phán quyết của 768 cặp chưa có nhãn.

Hai ví dụ đã được xem trước khi xây dựng quy tắc. Đây là kiểm tra trên mẫu phát triển, chưa đo khả năng tổng quát hóa hoặc điểm truy hồi. [Đối chiếu ngày 15/12](2026-12-15-merit-color-cpu-v3-all.md) trên sáu phần còn lại không ghi nhận thay đổi nào trên 817 GT và 393 âm khó.
