# 2026-12-12 — Direct-first cho 270 query CIRR còn cần rà

Codex gửi hai notebook bằng tài khoản Kaggle của Kim. Mục tiêu là đo số ảnh đích được Qwen3-VL-32B-Instruct xác minh sau khi bản sinh điều kiện trước vẫn chấm âm hoặc chưa rõ.

- Commit `9e03a4388b2559f9496e32b72f7e1819ac0632d3` với cây Git có thay đổi. Mỗi notebook đóng gói mã Python và config riêng, được kiểm tra SHA-256 trước khi gửi.
- Tập CIRR train gồm đúng 270 query có `needs_review=true` trong ba output đã hoàn thành của đợt 444 query. Trong số đó có 123 ảnh đích bị chấm âm và 147 ảnh đích ở trạng thái `uncertain`. Giữ tám ảnh shortlist gốc cho mỗi query và phân tách các query cùng `img_set` vào hai phiên.
- Giao thức `direct-first-v1` tối đa một lượt đầu và ba retry có ảnh cho ảnh đích. Sinh điều kiện text tối đa một lần khi Direct chưa xác minh được. Ảnh lần đầu có cạnh giới hạn 672 px, lượt kiểm tra chi tiết dùng 896 px.
- Cấu hình yêu cầu Qwen3-VL-32B-Instruct BF16 trên NVIDIA RTX PRO 6000, batch chính 8, batch kiểm lại 2 và giới hạn 16.200 giây mỗi notebook.
- Nhãn đề xuất offline có `train_eligible=false` và `valid_for_submission=false`.

## Lệnh đã chạy

```powershell
kaggle -W kernels push -p artifacts/kaggle/cirr-anchor-rejudge-kim-pending/kim-pending-01 --accelerator NvidiaRtxPro6000 --timeout 16200
kaggle -W kernels push -p artifacts/kaggle/cirr-anchor-rejudge-kim-pending/kim-pending-02 --accelerator NvidiaRtxPro6000 --timeout 16200
```

## Trạng thái

| Notebook | Số query | Nhãn ảnh đích ở bản cũ | Kaggle đã nhận lúc UTC+7 |
| --- | ---: | --- | --- |
| [Kim 01, v1](https://www.kaggle.com/code/thienkimtranvan/cirr-anchor-direct-first-32b-kim-pending-01/versions/1/log) | 135 | 64 âm, 71 chưa rõ | 05:57:24 |
| [Kim 02, v1](https://www.kaggle.com/code/thienkimtranvan/cirr-anchor-direct-first-32b-kim-pending-02/versions/1/log) | 135 | 59 âm, 76 chưa rõ | 05:57:31 |

Kế hoạch chọn query, hash ba ZIP đầu vào và biên nhận gửi notebook nằm tại `artifacts/kaggle/cirr-anchor-rejudge-kim-pending/`.

## Kết quả đã xác minh

Hai notebook hoàn tất. Hai ZIP đầu ra khớp checksum trong manifest, bao phủ đúng 270 query và đủ 2.160 cặp shortlist gốc. Các số dưới đây là số đo thực trên Qwen3-VL-32B-Instruct với 33.357.390.064 tham số.

| Notebook | Ảnh đích chấm dương | Ảnh đích chấm âm | Ảnh đích chưa rõ | Thời gian chạy | VRAM reserved đỉnh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kim 01 | 46/135 | 83 | 6 | 56 phút 24 giây | 70,36 GiB |
| Kim 02 | 40/135 | 89 | 6 | 53 phút 24 giây | 70,54 GiB |
| Tổng | 86/270 (31,85%) | 172 | 12 | — | — |

Trong 86 ảnh đích được xác minh, 26 qua Direct ngay lượt đầu và 60 qua sau retry. Lượt chốt dương dùng Direct cho 81 ca và dùng kiểm thuộc tính cho 5 ca. Tổng cộng có 903 lượt chấm ảnh đích, 244 lượt sinh điều kiện bằng text và 602 lượt chấm ứng viên. Trong 1.890 ứng viên ngoài ảnh đích, có 72 dương, 507 âm và 1.311 chưa rõ theo đề xuất. Cả 184 query chưa xác minh được ảnh đích tiếp tục ở hàng rà.

Với 123 ảnh đích bị bản cũ chấm âm, bản mới xác minh được 35. Với 147 ảnh đích mà bản cũ chấm `uncertain`, bản mới xác minh được 51. Quy trình nối tiếp hai bản xác minh tổng cộng 260/444 ảnh đích (58,56%), gồm 174 ca từ bản cũ và 86 ca bổ sung từ bản mới. Direct-first chỉ được chạy trên 270 ca bản cũ đưa vào hàng rà, nên tỷ lệ 31,85% có mẫu số khác tỷ lệ 174/444 của bản cũ.

Hai ZIP nằm trong các thư mục `output-01/` và `output-02/` dưới `artifacts/kaggle/cirr-anchor-rejudge-kim-pending/`.
