# 2026-12-27 — Reranker 2B có nhìn ảnh tham chiếu không

- **Người chạy:** Thắng, trên máy cá nhân.
- **Câu hỏi / giả thuyết:** Giữ nguyên câu và ứng viên, chỉ đổi ảnh tham chiếu thì điểm có đổi không? Ghi tên từng ảnh trong prompt có giúp câu hai ảnh không?
- **Commit:** `3c1e677` (bẩn).
- **Config:** phần `reranker` của [shared_qwen_lora_v10.yaml](../../configs/shared_qwen_lora_v10.yaml), ghi đè `batch_size=2` và `max_pixels=131072` để vừa VRAM. Bảng embedding token đặt trên CPU.
- **Dữ liệu / split:** 120 câu **train** giữ riêng cho V11 mà V10 chưa học (60 MERIT, 30 CIRR, 30 FashionIQ), lấy từ nhóm giữ riêng của bản chia V11 đầu tiên. ID nằm trong các tệp điểm. Bỏ 40 câu LaSCo vì máy chưa có ảnh. Không dùng val hay PinPoint.
- **Phần cứng:** RTX 4050 Laptop 6 GB, BF16, VRAM đỉnh 3,96 GiB. torch 2.14.1+cu126, transformers 5.24.1, peft 0.22.0.
- **Chế độ model:** `fallback_mode: false`. Qwen3-VL-Reranker-2B gốc và LoRA V10.
- **Trạng thái xuất:** `valid_for_submission: false`, đây là phép chẩn đoán trên tập con.
- **Phạm vi báo cáo:** Mỗi câu chỉ có 6 ứng viên: ảnh đích và 5 ảnh đầu của S1 không có nhãn đúng. MRR vì vậy không so được với các log khác. Khoảng tin cậy 95% bằng bootstrap theo câu.

## Lệnh đã chạy

```powershell
$env:HF_HUB_OFFLINE = "1"
.venv/Scripts/python.exe -u look.py plain.jsonl
.venv/Scripts/python.exe -u look_lab.py labelled.jsonl
```

Điểm thô nằm trong `artifacts/ref_probe/`. Script dùng một lần đã xóa. SHA-256 `plain.jsonl` `ea5dbb80…`, `labelled.jsonl` `6712ae4e…`.

## Kết quả

MRR của ảnh đích:

| Ảnh tham chiếu | 2B gốc | V10 |
| :--- | ---: | ---: |
| Đúng, 120 câu | 0,680 | 0,667 |
| Ảnh của câu khác | 0,457 | 0,436 |
| Không có ảnh | 0,464 | 0,453 |
| Đúng, 60 câu MERIT | 0,724 | 0,711 |
| Đổi chỗ hai ảnh, 60 câu MERIT | 0,678 | 0,677 |

- V10, ảnh đúng trừ ảnh của câu khác: +0,230 [+0,168; +0,295].
- V10, đúng thứ tự trừ đổi chỗ: +0,034 [−0,031; +0,097].
- V10 trừ 2B gốc với ảnh đúng: −0,013 [−0,061; +0,032].

Thêm chữ `[REF1]: ` và `[REF2]: ` trước từng ảnh, 60 câu MERIT, không train lại:

| | Prompt cũ | Có tên ảnh | Chênh lệch |
| :--- | ---: | ---: | :--- |
| 2B gốc | 0,724 | 0,766 | +0,042 [−0,009; +0,095] |
| V10 | 0,711 | 0,752 | +0,042 [+0,001; +0,088] |
| V10, đúng thứ tự trừ đổi chỗ | +0,034 | +0,077 | [+0,009; +0,151] khi có tên ảnh |

### Đổi `[REF1]` thành cách gọi tự nhiên

Cùng 60 câu MERIT, chỉ V10. "Trộn" dùng đều bốn cách: `the first image`, `the first photo`, `image 1`, `photo 1`. SHA-256 `wording.jsonl` `0ec7afa6…`.

| Chữ trong câu | Nhãn trước ảnh | MRR | So với hiện tại |
| :--- | :--- | ---: | :--- |
| `[REF1]` (hiện tại) | Không | 0,711 | |
| `[REF1]` | `[REF1]:` | 0,752 | +0,042 [+0,001; +0,088] |
| `image 1` | Không | 0,732 | +0,021 [−0,008; +0,058] |
| `image 1` | `Image 1:` | 0,738 | +0,027 [−0,021; +0,081] |
| Trộn | Không | 0,729 | +0,018 [−0,003; +0,046] |
| Trộn | `Image 1:` | 0,703 | −0,008 [−0,048; +0,031] |

## Nhận xét

- V10 có dùng ảnh tham chiếu. Điểm yếu là phân biệt vai trò của hai ảnh.
- Đổi `[REF1]` sang cách gọi tự nhiên không làm V10 kém đi trên mẫu này.
- Nhãn trước ảnh chưa có lợi ổn định. Nhãn `[REF1]:` tăng khi câu cũng viết `[REF1]`, còn nhãn `Image 1:` gần như không đổi hoặc giảm nhẹ khi câu viết tự nhiên. Đã thử năm biến thể trên cùng 60 câu, nên mức +0,042 có thể do ngẫu nhiên.

## Bước tiếp theo

V11 đổi toàn bộ `[REFn]` sang cách gọi tự nhiên và không thêm nhãn trước ảnh. Kiểm tra lại trên 110 câu MERIT của `data/cir/val`.
