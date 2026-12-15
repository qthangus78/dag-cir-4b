# 2026-12-13 — Chuẩn bị dữ liệu FashionIQ và MERIT

Ba lượt dưới đây do Codex chạy trên Windows tại commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Các tệp dùng để chuẩn bị dữ liệu nghiên cứu, `valid_for_submission: false`. [Nguồn, manifest và cách ghép với CIRR](../research/external-cir-import.md)

## FashionIQ và M-FashionIQ

Mục tiêu là giữ đủ 1.000 ảnh đích của 1.000 truy vấn train và bổ sung ứng viên gần theo từng nhóm. Dùng `retriever` của `configs/p0_native_rerank.yaml`, [BAAI/BGE-VL-large](https://huggingface.co/BAAI/BGE-VL-large/tree/40fb48217f521df22a2a5bf15edd52ed1146ef05) (MIT, 427.616.513 tham số đếm bằng PyTorch), BF16 trên RTX 4050 Laptop. Mã hóa chung ảnh tham chiếu và câu sửa đổi bằng model thật. Loại ảnh val trước khi xếp hạng.

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -u scripts/mine_fashion_cir_gallery.py --batch-size 48
```

Trong 44.618 ID train đủ điều kiện, 44.237 có URL và 1.481 URL trả HTTP 404. Đã mã hóa 42.756 ảnh và kiểm tra 1.000 danh sách Top 30. Ảnh đích có mặt tự nhiên trong Top 30 ở 213/500 truy vấn gốc và 141/500 truy vấn MMT. Gallery train cuối có 4.000 ảnh, gallery đánh giá có 4.120 ảnh. Tổng cộng 5.139 file gồm cả ảnh tham chiếu.

Lượt tiếp tục dùng lại 6.615 vector từ 13 lô, chạy 462,63 giây. Đọc cache, tải và mã hóa ảnh chiếm 425,85 giây. VRAM cấp phát đỉnh là 1.232,22 MiB. Xem `data/external_cir/fashion_bge/{run_config,summary}.json`. Đây là chi phí chuẩn bị gallery.

## MERIT gốc

Dùng CPU và [bản phát hành MERIT](https://huggingface.co/datasets/WeiChow/merit/tree/fd1c52c3ce3f1d53f7781afa64f350564cece6e8). Mẫu ban đầu gồm 600 truy vấn train và 80 truy vấn holdout. Các ID của holdout bị loại trước khi chọn train.

```powershell
.\.venv\Scripts\python.exe -u scripts/import_merit_cir.py --images-only train --workers 12
```

Sáu ID gặp HTTP 422 khi đọc theo lô. Gọi `fetch_assets` từng ID theo `positions.json` khôi phục đủ ảnh. Lượt xuất lại từ cache mất 12,00 giây. Có 25 ID train trùng pixel với holdout nên loại 15 truy vấn có tham chiếu hoặc ảnh đúng bị trùng. Còn 585 truy vấn và 1.901 ảnh gallery train sau gộp 1.969 ID. Có 1.011 ảnh tham chiếu duy nhất, gồm 839 ảnh chỉ dùng làm tham chiếu. Holdout giữ 80 truy vấn, 167 ID ảnh đúng và 284 ảnh gallery.

## MERIT giày

Cùng revision MERIT, chọn theo nhóm ảnh đích. Val dùng split test của bản phát hành. Trên CPU, lượt điền cache val dùng 16 luồng quét Parquet và 8 luồng lấy ảnh.

```powershell
.\.venv\Scripts\python.exe -u scripts/import_merit_shoes.py --workers 12 --index-workers 24
```

| Split | Mẫu xét | Đủ điều kiện | Truy vấn giữ lại | ID ảnh đúng | Ảnh tham chiếu | Chỉ tham chiếu | Gallery trước → sau gộp | File ảnh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 180 | 179 | 150 | 150 | 301 | 293 | 517 → 507 | 800 |
| Val | 40 | 37 | 30 | 39 | 60 | 60 | 68 → 68 | 128 |

Đã tải đủ 974 ID train và 180 ID val. Train mất 1.177,11 giây kể cả chờ HTTP 429. Xuất lại train và val từ cache mất 7,68 và 0,90 giây, giữ nguyên SHA-256 mẫu đã khóa. Xem `run_config.json` và `val/run_config.json` trong `data/external_cir/merit_shoes/`.

Hai ID âm train trùng pixel với ảnh đúng của cùng truy vấn nên ID đại diện giữ nhãn dương. Đã đối chiếu hash pixel và ID giữa các split MERIT sau lọc, không còn ảnh chung. Các manifest MERIT gốc giữ nguyên checksum.
