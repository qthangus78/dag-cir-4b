# YYYY-MM-DD — Tên thí nghiệm

- **Người chạy:**
- **Câu hỏi / giả thuyết:**
- **Commit:** `abc1234` (sạch | bẩn)
- **Config:** `configs/....yaml` + các giá trị ghi đè
- **Dữ liệu / split:** vd CIRR val
- **Phần cứng:** GPU/CPU, RAM/VRAM, batch size, dtype
- **Chế độ model:** Ghi `fallback_mode` và thành phần fallback nếu có.
- **Trạng thái xuất:** Ghi `valid_for_submission` và lý do nếu là `false`, ví dụ xuất tập con hoặc chạy fallback.
- **Phạm vi báo cáo:** Ghi split, số truy vấn và giới hạn diễn giải. Nêu rõ số liệu thực đo hay ước tính từ replay.

## Lệnh đã chạy

```powershell

```

## Kết quả

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | | | | | |
| Recall | | | | | |

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | |
| Độ trễ trung bình / truy vấn (ms) | |
| Độ trễ P95 / truy vấn (ms) | |
| RAM / VRAM đỉnh | |
| Thời gian indexing offline | |

## Nhận xét

Điều gì hiệu quả, điều gì không, kèm 1–2 ví dụ truy vấn cụ thể.

## Bước tiếp theo
