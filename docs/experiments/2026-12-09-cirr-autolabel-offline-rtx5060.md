# 2026-12-09 — Kiểm tra bộ gán nhãn CIRR train offline trên RTX 5060

- **Người chạy:** Codex theo yêu cầu của Bảo.
- **Câu hỏi:** Luồng mine → score → export có chạy bằng model thật trên laptop 8 GB và với snapshot local khi bị chặn mạng không? Bundle nào cần đưa lên Kaggle RTX PRO 6000 không Internet?
- **Commit:** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây Git có thay đổi. Có thay đổi tài liệu public P0 của người dùng từ trước lượt này; không dùng trạng thái bẩn làm bằng chứng cho submission.
- **Config:** `configs/cirr_autolabel.yaml`; bf16; image batch 32, query batch 16, reranker batch 4, retrieval K=20, `max_pixels=262144`; giới hạn 8 query và gallery debug 128 ảnh.
- **Dữ liệu:** CIRR train chính thức, chọn query bằng shuffle seed 42. Đọc train để chia nhóm ảnh liên thông; không đọc PinPoint, val hoặc test1. Gallery 128 gồm ảnh bắt buộc của các query và ảnh train bổ sung; không đại diện phép đo retrieval trên full gallery.
- **Model:** BGE-VL-large revision `40fb48217f521df22a2a5bf15edd52ed1146ef05`; Qwen3-VL-Reranker-2B revision `4bd860ac4f15ad1897a214615cccc700f8f71818`.
- **Phần cứng:** NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB, Windows; Python 3.13.17, torch `2.11.0+cu128`, torchvision `0.26.0+cu128`, transformers `5.26.0`, qwen-vl-utils `0.0.14`, numpy `2.5.4`; OMP/MKL 6 threads.
- **Chế độ:** model thật, `fallback_mode: false`, `valid_for_submission: false` vì đây là dữ liệu chuẩn bị train, không phải kết quả nộp. Không báo mAP/Recall hoặc lợi ích chất lượng từ lượt này. Không train student/head.

## Lệnh thực tế của lượt offline cuối

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
$env:HF_HOME = Join-Path (Get-Location) 'artifacts/autolabel_empty_hf_final'
$env:HF_MODULES_CACHE = Join-Path (Get-Location) 'artifacts/autolabel_empty_hf_final/modules'
$env:PYTHONPATH = Join-Path (Get-Location) 'artifacts/autolabel_network_block'
.\artifacts\cuda_env\Scripts\python.exe -B -u scripts/prepare_cirr_pseudo_labels.py `
  --data-dir data/CIRR --output-dir outputs/cirr_autolabel_offline_final `
  --backbone-model outputs/cirr_autolabel_upload/models/bge `
  --reranker-model outputs/cirr_autolabel_upload/models/reranker `
  --limit-queries 8 --limit-gallery 128
```

Trước lượt chạy, `HF_HOME` là đường dẫn mới không có weights. Thư mục `PYTHONPATH` chứa `sitecustomize.py` dưới đây, được các subprocess kế thừa; cấm kết nối socket thay vì chỉ dựa vào cờ offline:

```python
import socket
def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled for offline smoke test")
socket.socket.connect = blocked
socket.socket.connect_ex = blocked
```

CLI tự đặt `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`. Dynamic Python của BGE được nạp từ snapshot local vào module cache mới. Lượt đầu và lượt sau khi đổi cache-check source là các lượt kiểm đường chạy; chỉ lượt `outputs/cirr_autolabel_offline_final` dùng source cuối cho các số dưới đây.

## Kết quả thực đo

| Mục | Giá trị |
| --- | ---: |
| Query / gallery debug | 8 / 128 |
| Cặp được teacher chấm | 160 |
| Pha mine, gồm nạp BGE và tạo index | 11,6365 giây |
| Thời gian đến khi gallery cache hoàn tất, gồm nạp model | 10,9044 giây |
| Pha chấm teacher, không gồm nạp Qwen | 31,7618 giây |
| Throughput pha chấm | khoảng 5,04 cặp/giây |
| Đỉnh VRAM cấp phát PyTorch ở pha chấm | 4.698.290.688 byte (4,38 GiB) |
| BGE tham số đếm thật | 427.616.513 |
| Qwen tham số đếm thật | 2.127.532.032 |
| Tổng tham số đếm thật | 2.555.148.545 ≤ 4B |

Đây là số đo pha chuẩn bị nhãn, không phải độ trễ mỗi query của hệ thống retrieval cuối; không bao gồm mọi chi phí hash input trước phase. Không suy throughput RTX PRO 6000 từ số laptop này.

Pilot có 3 query calibration, 5 query train, không có query audit. Calibration có 3 positive/12 negative, thấp hơn mức tối thiểu 30 mỗi lớp, nên **không tạo ngưỡng pseudo-label**. Export train giữ 5 positive và 20 negative gốc, 41 unjudged ở trạng thái unknown; loại 34 cặp có candidate thuộc nhóm ảnh reserved. Chưa có bằng chứng chất lượng của nhãn teacher trên full train.

Artifact: `outputs/cirr_autolabel_offline_final/{candidates_meta.json,teacher_scores.jsonl,parameter_audit.json,score_profile.json,quality_report.json,pseudo_labels.jsonl}`; console ở `outputs/cirr_autolabel_offline_final.log`.

- Candidates SHA256: `83967d2d67004a2fa8e062b88c11b72b93a63bd19f7ce7c513231d9ce81ea1e2`.
- Scores SHA256: `e67ecdb450ef6f7704df6091d7b578839549a2c997c21ef6f2aa9a2c4c06eecb`.
- Labels SHA256: `242f5235962a1c25164c9418904e3104acb296f13d7aa0fc85e7b27d4370ad93`.

## Bundle và kiểm thử

- Bundle bàn giao: `outputs/cirr_autolabel_kaggle_offline/`, khoảng 6,758 GiB; ZIP ngoài `outputs/cirr_autolabel_kaggle_offline.zip` có 7.256.624.994 byte.
- Archive train 1.829.217.553 byte, 16.943 entries gồm 16.939 ảnh và 4 file annotation/license/README; không chứa val/test1/PinPoint.
- Snapshot BGE/Qwen đã copy thành file thật. Source trong `code.zip` được đối chiếu với source cuối. Notebook code cells compile thành công.
- 42 wheel Linux cho mỗi Python cp311/cp312/cp313; kiểm METADATA cho dependency closure và version bounds đều khớp, ngoại trừ torch/torchvision/triton dùng stack Kaggle có sẵn. Portable wheel dùng numpy 2.2.6, Pillow 11.3.0, PyYAML 6.0.3, av 16.0.1; khác một số phiên bản Windows local nên vẫn cần pilot Kaggle.
- `python -B -m unittest discover -s tests -v`: **65 tests PASS**, 6,885 giây trong `.venv` CPU. Bao gồm 8 test mới cho nhãn, nhóm ảnh, guard, path traversal, cache tail, source hash và single-writer lock.
- Compliance auditor đã rà chỉ đọc và kết luận PASS sau khi sửa kiểm source của score/export.
- Resume cùng run bằng đường dẫn weights chuyển từ bundle draft sang bundle bàn giao: mine và score báo toàn bộ đã cache, không nạp/chấm model lại; SHA256 nhãn giữ nguyên. Log ở `outputs/cirr_autolabel_resume.log`.

## Bước tiếp theo

Chạy pilot 64 query trên Kaggle với Internet tắt để kiểm Python/Torch/CUDA thật và dependencies Linux, sau đó mới chạy full trong output mới. Chưa thực chạy Linux hoặc Kaggle RTX PRO 6000 trong lượt này. Đọc quality report và kiểm chứng teacher trên nhãn CIRR có sẵn trước khi quyết định train bằng pseudo-label. Sinh paraphrase và mẫu nhiều reference chưa được triển khai.
