# 2026-12-30 — Trừ vector trung bình của kho ảnh, chọn trên CIRCO

**Trên 7.635 câu PinPoint, Overall đạt 0,270867 khi không gộp và 0,277030 khi gộp.** Nhóm chọn cấu hình trên 151 câu CIRCO và khóa trước khi đọc nhãn PinPoint (DR-02).

- **Câu hỏi:** có cách nào không cần train, chọn được trên CIRCO, mà tăng điểm rõ ràng không?
- **Commit** `2c6b361`, cây Git có thay đổi. Mã ở [centered_fusion.py](../../kaggle/centered_fusion.py).
- **Dữ liệu và model:** vector [V2-D](2026-12-28-wemm-query-v2.md) và điểm V12-D đã lưu của [lượt 50 + 20 + 20](2026-12-30-third-round.md). Không train, không chạy lại model, không thêm tham số (3.987.925.824).
- **Phần cứng:** laptop RTX 4050 6 GB. Không dùng GPU Kaggle.
- **Trạng thái:** `fallback_mode: false`. Bản gộp còn chờ TA xác nhận.

## Cách tính

Vector trung bình của kho ảnh có độ dài 0,517 trên val và 0,535 trên PinPoint, tức là mọi vector đều lệch về cùng một hướng. Trừ vector này khỏi vector ảnh và vector câu hỏi rồi chuẩn hóa lại, sau đó mới tính cosine. Cosine mới dùng ở hai chỗ: điểm truy hồi khi trộn và độ giống nhau khi cộng điểm. Mức trừ ảnh gần trùng ảnh tham chiếu vẫn dùng cosine gốc.

## Chọn trên CIRCO

**Lượt tìm đầu, trước V12-D.** Thử năm cách trên 151 câu. Mốc hiện tại có recall@50 0,9336 và mAP@10 0,5912. Bảng ghi mức tăng qua kiểm định chéo 5 phần theo nhóm ảnh tham chiếu.

| Cách | Recall@50 | mAP@10 |
| :--- | :--- | :--- |
| **Trừ vector trung bình** | +0,0153 [+0,0018 đến +0,0338] | +0,0253 [+0,0084 đến +0,0431] |
| Hạ ảnh hay lọt top (CSLS) | −0,0037 [−0,0125 đến +0,0045] | +0,0019 [−0,0083 đến +0,0108] |
| Chuẩn hóa theo ngân hàng câu hỏi (QB-Norm) | −0,0047 [−0,0113 đến +0,0003] | −0,0035 [−0,0120 đến +0,0046] |
| Thêm vector ảnh tham chiếu | +0,0058 [−0,0098 đến +0,0236] | −0,0033 [−0,0241 đến +0,0185] |
| Trộn vector không LoRA | +0,0038 [−0,0021 đến +0,0133] | +0,0053 [−0,0038 đến +0,0151] |

**Sau V12-D.** Nhóm so sánh với cấu hình dùng cosine gốc trên cùng danh sách ứng viên. Chỉ đổi cấu hình khi cận dưới của khoảng tin cậy 95% qua kiểm định chéo lớn hơn 0. Cả 5 phần đều chọn trừ toàn bộ vector trung bình, độ rộng 0,05, mức cộng 0,5 và trọng số 0,8.

| Nhóm val | Chênh Overall, có thêm ảnh | Chênh Overall, không thêm ảnh |
| :--- | :--- | :--- |
| CIRCO, 151 câu | **+0,0083 [+0,0034 đến +0,0141]** | +0,0075 [+0,0031 đến +0,0125] |
| Từ 5 ảnh đúng, ngoài CIRCO | +0,0009 [−0,0047 đến +0,0064] | +0,0005 [−0,0050 đến +0,0058] |
| Từ 3 ảnh đúng, ngoài CIRCO | −0,0012 [−0,0060 đến +0,0030] | −0,0014 [−0,0062 đến +0,0027] |
| Toàn val, 1.403 câu | +0,0042 [+0,0009 đến +0,0073] | +0,0035 [+0,0002 đến +0,0065] |

## Kết quả trên PinPoint

Trên PinPoint, nhóm chỉ xếp lại 90 ảnh đã chấm cho mỗi câu.

| Bản | Overall | mAP@1 | mAP@10 | Recall@10 | Recall@50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Trừ trung bình, không gộp | 0,270867 | 0,359921 | 0,246616 | 0,301502 | 0,482162 |
| Trừ trung bình, gộp | 0,277030 | 0,363458 | 0,255229 | 0,309605 | 0,492778 |

| Nhóm, không gộp | Câu | Overall |
| :--- | ---: | ---: |
| Một ảnh | 6.629 | 0,298374 |
| Hai ảnh | 1.006 | 0,089601 |

## Nhận xét

- Bộ đã khóa trên CIRCO gồm cả ảnh mới của lượt tìm đã trừ trung bình. PinPoint còn 25.369 ảnh như vậy chưa có điểm V12-D nên chưa đo phần này.
- Lượt tìm đầu không tăng ở mọi nguồn: recall@50 của MERIT, câu nhiều ảnh, giảm 0,0182 [−0,0364 đến −0,0045].
- 49 câu CIRCO nằm trong 169 câu đã dùng để chọn mức cộng, và toàn bộ val đã dùng để chọn hai adapter.
- Vector trung bình của PinPoint lấy từ kho ảnh, không dùng nhãn hay câu hỏi.
- Chưa chạy unit test. Không đo độ trễ, RAM hay VRAM đỉnh.

## Lệnh đã chạy

```powershell
.venv/Scripts/python.exe -B outputs/circo_tuning/first_search.py <thư mục có state.pkl, base.pkl, G.npy>
.venv/Scripts/python.exe -B outputs/circo_tuning/centered.py <cùng thư mục>
.venv/Scripts/python.exe -B kaggle/centered_fusion.py rank
.venv/Scripts/python.exe -B kaggle/centered_fusion.py score
```

Số liệu ở `outputs/circo_tuning/` và `outputs/centered_fusion/`, không đưa vào Git.
