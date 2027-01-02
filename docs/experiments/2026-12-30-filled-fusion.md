# 2026-12-30 — Cho ảnh chưa chấm vào danh sách, chọn trên CIRCO

**Trên đủ 7.635 câu PinPoint, bản gộp đạt Overall 0,278365, tăng 0,001335 [+0,000694 đến +0,002089] so với [bản trừ vector trung bình](2026-12-30-centered-fusion.md). Bản không gộp đạt 0,271387, tăng 0,000520 [+0,000143 đến +0,000937].** Cấu hình chọn trên 151 câu CIRCO và khóa trước khi đọc nhãn PinPoint (DR-02).

- **Câu hỏi:** từ bản 0,277030, còn cách nào không cần train và không cần GPU Kaggle để tăng tiếp?
- **Commit** `2c6b361`, cây Git có thay đổi. Mã ở [filled_fusion.py](../../kaggle/filled_fusion.py).
- **Dữ liệu và model:** vector V2-D và điểm V12-D đã lưu của [lượt 50 + 20 + 20](2026-12-30-third-round.md). Không train, không chạy lại model, không thêm tham số (3.987.925.824).
- **Phần cứng:** laptop RTX 4050 6 GB.
- **Trạng thái:** `fallback_mode: false`. Bản gộp còn chờ TA xác nhận.

## Cách tính

Vector câu hỏi được kéo 0,5 về trung bình của 90 ảnh đã chấm, có trọng số là điểm V12-D. Vector mới lấy thêm 150 ảnh. Điểm V12-D của ảnh mới được ước lượng từ các ảnh đã chấm giống nó, cùng độ rộng 0,05, và thấp dần khi không có ảnh nào đủ giống. Điểm ước lượng nhân 0,75 rồi xếp chung với 90 ảnh cũ. Trung bình 4,2 ảnh mới vào top 50 mỗi câu trên PinPoint.

## Chọn trên CIRCO

Nhóm thử 202 cấu hình thuộc bảy nhóm ý tưởng. Bảng dưới đây trích sáu nhóm. Mốc Overall của bản trừ vector trung bình là 0,7057. Nhóm chỉ chọn cấu hình khi cận dưới của khoảng tin cậy 95% qua kiểm định chéo 5 phần lớn hơn 0.

| Nhóm | Chênh Overall qua kiểm định chéo |
| :--- | :--- |
| Bỏ thêm hướng chính, làm trắng vector | −0,0020 [−0,0058 đến +0,0001] |
| Kéo câu hỏi về ảnh được V12-D nhận | 0, luôn giữ cách cũ |
| Đổi thang điểm V12-D | −0,0009 [−0,0035 đến +0,0011] |
| Trừ trung bình riêng cho câu hỏi | 0, luôn giữ cách cũ |
| Thêm ảnh chưa chấm, tìm bằng câu hỏi gốc | +0,0005 [−0,0003 đến +0,0013] |
| **Thêm ảnh chưa chấm, tìm bằng câu hỏi đã kéo** | **+0,0008 [+0,00001 đến +0,0016]** |

Kiểm tra bộ đã chọn trên các nhóm val khác:

| Nhóm | Câu | Chênh |
| :--- | ---: | :--- |
| Từ 5 ảnh đúng, ngoài CIRCO | 120 | −0,0002 [−0,0007 đến +0,0002] |
| Từ 3 ảnh đúng, ngoài CIRCO | 320 | −0,0001 [−0,0007 đến +0,0005] |
| Một ảnh đúng | 711 | +0,0008 [+0,0001 đến +0,0017] |
| Toàn val | 1.403 | +0,0004 [−0,0001 đến +0,0010] |

## Kết quả trên PinPoint

| Bản | Overall | mAP@1 | mAP@10 | Recall@10 | Recall@50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Trước, không gộp | 0,270867 | 0,359921 | 0,246616 | 0,301502 | 0,482162 |
| **Thêm ảnh, không gộp** | 0,271387 | 0,359921 | 0,246763 | 0,302039 | 0,485993 |
| Trước, gộp | 0,277030 | 0,363458 | 0,255229 | 0,309605 | 0,492778 |
| **Thêm ảnh, gộp** | 0,278365 | 0,365029 | 0,256519 | 0,311427 | 0,496822 |

## Nhận xét

- Trên CIRCO bộ này qua ngưỡng rất sát và là một trong bảy nhóm đã thử, nên bằng chứng trên val yếu.
- Khi không thêm ảnh, mã mới cho 7.342 trên 7.635 danh sách giống hệt bản cũ và trung bình 49,998 trên 50 ảnh trùng, do khác làm tròn.
- Các giới hạn về val của bản trước vẫn áp dụng.
- Chưa chạy unit test. Không đo độ trễ, RAM hay VRAM đỉnh.

## Lệnh đã chạy

```powershell
.venv/Scripts/python.exe -B outputs/circo_tuning/beyond.py <thư mục có state.pkl, base.pkl, G.npy>
.venv/Scripts/python.exe -B kaggle/filled_fusion.py check <cùng thư mục>
.venv/Scripts/python.exe -B kaggle/filled_fusion.py rank
.venv/Scripts/python.exe -B kaggle/filled_fusion.py score
```

Số liệu ở `outputs/circo_tuning/beyond.json` và `outputs/filled_fusion/`, không đưa vào Git.
