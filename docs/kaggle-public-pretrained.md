# T4x2: model gốc≤4B, toàn public và ZIP Codabench

Đây là workflow T4 ưu tiên hiện tại. **Không dùng notebook residual DAG/training cũ**
cho mục tiêu này. Không train/fine-tune/teacher/head; T4x2 Internet ON.

**Chạy riêng BGE100 + Qwen:** [hướng dẫn và notebook](kaggle-public-bge100.md).
Sinh bằng `python kaggle/shared/build_public_notebooks.py --experiments bge100`.
Chỉ một arm, không chạy lại BGE50/ensemble. Mặc định **experiment** không cần commit;
submission là chế độ riêng theo [ADR0023](decisions/0023-bge100-public-experiment.md).

## Ba notebook độc lập

Sinh tại `outputs/kaggle_public_notebooks/`:

| File | ZIP từng phương pháp | Max neural trong job |
| --- | --- | ---: |
| cirr_public_bge_qwen_t4x2.ipynb | BGE-only; BGE50+Qwen; BGE100+Qwen | 2,555B |
| cirr_public_clipstral_qwen_t4x2.ipynb | Clipstral-only; Clipstral50+Qwen; BGE+Clipstral RRF50/union100+Qwen | 3,797B |
| cirr_public_siglip2_qwen_t4x2.ipynb | SigLIP2-only; SigLIP2 Top50+Qwen; BGE+SigLIP2 RRF50/union100+Qwen | 3,692B |

Chạy **BGE trước**, sau đó thử Clipstral/SigLIP2 tùy tài nguyên. Không gộp ba notebook
thành một pipeline. Từng notebook dùng chung Qwen scores giữa các arm, chia query hai GPU.
Full4181query, không pilot/subset vì output cần đầy đủ public. Có forward nhỏ/CUDA/import
preflight và calibration trước job dài. Rerank OOM chỉ chia batch, không đổi phương pháp.

## Public data

Gói `data/cirr-public-data.zip` chỉ có nested ZIP chứa CSV, **không chứa ảnh**.
Generator kiểm hash gói gốc và nhúng đúng public-inputs.zip vào notebook; không cần
upload CSV riêng. Trong Kaggle Add Input, gắn **cirr_dataset bạn đã upload**, ảnh đọc theo
location trong images.csv và kiểm manifest/hash. Không tải mirror, không đọc train-data.zip.
ID public giữ nguyên; không dùng ZIP kết quả CIRR lab cũ để nộp.

## Chuẩn bị trên Windows, người dùng chạy

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\kaggle\prepare_public_notebooks.ps1
```

Script sinh notebook experiment, cập nhật bản notebook lịch sử để kiểm golden tests nhất quán,
chạy toàn bộ unittest và lưu log trong `outputs/public_prepare_<timestamp>/`.
Không model/install/package/upload/commit. Nếu test lỗi, báo agent kiểm log.

**Chạy thí nghiệm không cần commit:** dùng notebook EXPERIMENT, có snapshot/hash và
valid_for_submission:false; chỉ CSV/JSON/results, không tạo ZIP bài nộp.

**Chỉ khi chuẩn bị nộp theo AGENTS mới cần commit sạch.** Workspace hiện có nhiều thay đổi chưa commit.
Bạn review rồi tự commit source/config/tests/docs cần dùng (không git add data/outputs/weights).
Không dùng `git add .` thiếu kiểm soát. Sau khi `git status --porcelain` sạch, chạy:

```powershell
.\.venv\Scripts\python.exe -B kaggle/shared/build_public_notebooks.py --run-mode submission
```

Ở mode submission generator in **READY_SUBMISSION** khi source sạch, **PREVIEW** nếu chưa sạch;
PREVIEW dừng trước network/GPU. Mode experiment luôn in **EXPERIMENT**, kể cả source chưa commit.
File submission có suffix `_submission` riêng. Notebook nằm outputs ignored để không làm checkout
bẩn chỉ vì nhúng commit/hash. Bản notebook trước ghi đè được giữ bằng suffix hash.

## Chạy và lấy điểm

1. Import notebook EXPERIMENT để đo; chọn **T4x2 / Internet ON**, Add Input cirr_dataset.
2. Run All; xem gallery/query/pair counters, ETA, calibration, VRAM và log trực tiếp.
3. Mode experiment cho ZIP tổng log/results và CSV/JSON riêng. Chỉ mode submission từ
   source sạch mới cung cấp từng ZIP submission riêng. Khi đã review/preflight, nộp từng
   file `public_<profile>_<run>_<arm>_submission.zip`, không nộp ZIP tổng results.
4. Mỗi ZIP bài nộp chỉ có submission.csv. Diagnostics bên cạnh có valid_for_submission,
   exact audit, source/config/phase hashes; giữ chúng để review trước khi upload.
5. Nhóm trưởng kiểm preflight/phase và tự upload Codabench. Chỉ lúc nhận điểm thật mới
   điền docs/submissions/log.md; notebook không đăng nhập, giữ mật khẩu hoặc tự nộp bài.

`local_public_metrics.json` là metric tính từ nhãn CIRR val công khai **sau inference**,
không phải điểm máy chủ. `comparison.json` giữ codabench_score=null và không tự chọn
winner để upload. Mọi số đo mới cần được review; chưa có GPU run của workflow mới này.
Giữ các ZIP gốc trong kaggle_results rồi báo agent kiểm. Load/warmup/calibration/indexing
tách inference; shared/concurrent timing không là latency riêng từng phương pháp.
