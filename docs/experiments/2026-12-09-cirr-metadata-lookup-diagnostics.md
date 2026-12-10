# 2026-12-09 — Lazy reference lookup và chẩn đoán bước chờ trước GPU

- **Người chạy:** Codex theo phản hồi notebook Kaggle của Bảo.
- **Câu hỏi:** Có lượt dò đường dẫn thừa khi đọc CIRR không? Sửa lookup có giữ nguyên query/nhãn và chạy qua mine/score/export bằng model thật không?
- **Commit:** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây Git bẩn; source và artifact debug không dùng để nộp.
- **Config:** `configs/cirr_autolabel.yaml`, seed 42, bf16, image/query/reranker batch 32/16/4, retrieval K=20. Lượt GPU giới hạn 4 query và gallery debug 64 ảnh.
- **Dữ liệu:** CIRR train; không dùng PinPoint, val hoặc test1. Harness đếm dùng đủ 28.225 annotation / 16.939 ảnh train, thay resolver bằng hàm đếm không thực hiện filesystem probing.
- **Phần cứng:** RTX 5060 Laptop 8 GB, Python 3.13.17, torch `2.11.0+cu128`, torchvision `0.26.0+cu128`, transformers `5.26.0`, qwen-vl-utils `0.0.14`, numpy `2.5.4`, OMP/MKL 6 threads.
- **Chế độ:** model thật, `fallback_mode: false`, `valid_for_submission: false` vì đây là chuẩn bị nhãn/debug, không phải submission. Không train model, không đo chất lượng retrieval hoặc tuyên bố tăng điểm.

## Phát hiện và kiểm tra nhãn

`mapping.get(reference_id, resolve(reference_id))` tính tham số default trước khi gọi `get`, ngay cả khi ID đã có. Trên mount từ xa, những lượt resolve/stat không cần thiết có thể tốn nhiều thời gian. Đổi sang `mapping.get(reference_id) or resolve(reference_id)` trong loader official và unified; giữ fallback cho ID thật sự không có.

Harness cùng annotation thực, so class từ `git show HEAD:src/data/cirr_dataset.py` và class sửa:

| Bản | Lượt gọi resolver | Query | Gallery |
| --- | ---: | ---: | ---: |
| Cũ | 45.164 | 28.225 | 16.939 |
| Sửa | 16.939 | 28.225 | 16.939 |

Query ID, reference ID/path, caption, group members và qrels có cùng SHA256 `8bbf6ce30b88a9787fcf69d1597209576263401907d838d79047f9c7b69f3c2d`. Đây là phép đếm lời gọi, **không phải phép đo tăng tốc filesystem/Kaggle**. Bằng chứng ở `outputs/cirr_metadata_lookup_check.json`.

## Lượt GPU kiểm luồng sau sửa

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
$env:CIR_TRACEBACK_INTERVAL = '90'
.\artifacts\cuda_env\Scripts\python.exe -B -u scripts/prepare_cirr_pseudo_labels.py `
  --data-dir data/CIRR --output-dir outputs/cirr_diagnostic_rtx5060_smoke `
  --backbone-model outputs/kaggle_components/cirr_runtime/models/bge `
  --reranker-model outputs/kaggle_components/cirr_runtime/models/reranker `
  --limit-queries 4 --limit-gallery 64
```

| Mục | Thực đo |
| --- | ---: |
| Query / cặp teacher chấm | 4 / 80 |
| Pha mine, gồm nạp model và gallery cache | 9,1237 giây |
| Thời gian tới gallery cache, gồm nạp model | 8,3480 giây |
| Pha chấm, không gồm nạp Qwen | 21,2671 giây |
| VRAM cấp phát đỉnh PyTorch pha chấm | 4.694.449.664 byte |
| Tổng tham số đếm thật | 2.555.148.545 |

Các số pha không bao gồm mọi bước đọc dữ liệu/hash trước khi nạp model. Không dùng chúng làm độ trễ end-to-end hoặc dự báo tốc độ RTX PRO 6000. Không có mAP/Recall trong phép kiểm này.

Hai query calibration, hai query train, chưa có audit. Calibration chỉ có 2 positive/8 negative nên chưa sinh ngưỡng. Export giữ 2 positive/8 negative gốc và 14 unknown, loại 16 cặp candidate thuộc nhóm reserved. Nhãn SHA256 `49c5bbf5ac84067d323b9f2f6b7c880187e3000ae17f9aec04d30a998bbc17fa`. Artifact ở `outputs/cirr_diagnostic_rtx5060_smoke/`, log `.log` cạnh thư mục.

## Chẩn đoán và notebook bàn giao

`kaggle/cirr_autolabel_diagnostic.ipynb` nhúng hai file source sửa vào overlay nhỏ tại working, cập nhật manifest/hash và chọn OUTPUT mới. Không sửa Dataset mount, không yêu cầu upload lại. Model/dependency vẫn dùng runtime đã có. Giữ nguyên guard và auditor.

Log `[Data]`, `[Integrity]`, `[Mine]`, `[Score]` cho biết pha. Heartbeat mỗi 15 giây ghi PID, trạng thái, CPU tích lũy, RAM, I/O vào `process_status.json`. Stack trace định kỳ 90 giây giúp xác định dòng chờ, không tự chứng minh deadlock. Hủy cell mới dừng process group riêng; cleanup phiên cũ chỉ khớp script và output cụ thể, không kill toàn bộ Python.

**89 unittest PASS**, 7,716 giây, gồm test lazy lookup, progress callback, fallback missing-ID, heartbeat, scope cleanup, dừng process và descendants, source overlay và compile notebook. Compliance auditor rà source kết luận PASS.

## Giới hạn và bước tiếp theo

Chưa chạy bản sửa trên Kaggle. Screenshot preflight sạch, weights ready, GPU mới có context không đủ xác nhận process bị treo hoặc rằng lookup là nguyên nhân duy nhất. Chạy notebook chẩn đoán mới và lấy 20–40 dòng log cuối/stack/I/O nếu còn chờ lâu. Đường dẫn nguồn, nội dung nhãn và phương pháp không thay đổi; cache cũ sẽ bị từ chối khi source hash khác.
