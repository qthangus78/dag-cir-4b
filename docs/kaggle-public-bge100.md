# BGE100 + Qwen HF — public test trên T4x2

Notebook riêng: **`outputs/kaggle_public_notebooks/cirr_public_bge100_qwen_t4x2.ipynb`**.
Profile `bge100` trong `configs/kaggle/public_t4x2.yaml`, dùng runner public đã có.
Chỉ một phương pháp BGE100+Qwen; không train/head/teacher, không chạy thêm BGE50,
Clipstral hoặc SigLIP2. Ngân sách **2.555.148.545param**, auditor đếm exact runtime,
tính cả BGE indexing đã unload; không thay model/budget của ADR0022.

## Chuẩn bị và test trên Windows

Notebook được sinh từ source hiện tại, giữ snapshot/checksum và Git dirty state.
Mặc định **experiment**, được chạy với thay đổi chưa commit; mọi output
`valid_for_submission:false`. Không cần commit để đo public, không tự tạo ZIP nộp.

Tại repo, người dùng chạy:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\kaggle\prepare_public_notebooks.ps1 -Experiments bge100
```

Script sinh riêng notebook BGE100, cập nhật notebook lịch sử cần cho golden tests,
chạy unittest và lưu `outputs/public_prepare_<timestamp>/prepare.log`.
Không cài package, tải weights, chạy pipeline pretrained, commit hoặc upload.
Nếu test lỗi, giữ log và báo agent kiểm; không dùng kết quả test cũ để xác nhận thay đổi mới.

Chỉ sinh lại notebook (không test/model):

```powershell
.\.venv\Scripts\python.exe -B kaggle/shared/build_public_notebooks.py --experiments bge100 --run-mode experiment
```

## Chạy Kaggle

1. Import đúng file BGE100 ở trên. Chọn **T4 x2 / Internet ON**.
2. Add Input Dataset **cirr-dataset đã upload** của bạn. Không cần upload code, CSV,
   checkpoint hoặc weights. Ảnh đọc từ component CIRR có manifest; không tải lại mirror.
3. CSV public chính thức được nhúng từ `data/cirr-public-data.zip/public-inputs.zip`,
   kiểm SHA256 gói gốc `02c82c2a1987563af45570bd9077e92f2fbdb24cfe86dc8c267d6bac81558795`.
   Chỉ đọc public-inputs, không mở train-data.zip. Giữ nguyên ID CSV; ảnh gallery
   được kiểm checksum với Input manifest trước neural inference.
4. Run All: toàn **4181query/2297ảnh**, BGE Top100 → Qwen HF →
   `0,32minmax(cosine)+0,68Pyes` → **output50**. Raw instruction, FP16 BGE/Qwen.
   Không đổi alpha, chọn query hoặc chọn checkpoint trong run.
5. BGE encode/index/search rồi unload; hai GPU Qwen chia query rời, khoảng2091/2090query,
   tổng **418.100cặp**. Mỗi GPU một bản sao cùng Qwen weights. Hai T4 không là một GPU32GB.
   Calibrate batch4/8/16/32 theo throughput, allocated≤12GiB/free≥2GiB mỗi GPU;
   OOM chỉ chia batch, batch1 lỗi phải dừng. Không tự đổi pixel/prompt/dtype/model.
6. Xem log trực tiếp phase, gallery/query/pair counters/tổng, calibration thử/chọn,
   batch, throughput/ETA, VRAM allocated/reserved/free. Load/warmup/calibration/indexing
   tách inference; concurrent wall và completion span không là online serial latency.

## Kết quả cần giữ

Cell cuối cho ZIP tổng `public_bge100_t4x2_<run>_results.zip` và CSV/JSON/diagnostics
riêng của `bge100_qwen`. Cần `comparison.complete:true`, query_count4181,
unique_scored_pairs418100, đúng một method, exact audit≤4B và không fallback.
`local_public_metrics.json` đọc nhãn CIRR val **sau khi ranking cố định**, không dùng
vào candidate/fusion và không phải điểm Codabench. `codabench_score:null`.

Giữ ZIP gốc trong `kaggle_results/` rồi báo agent kiểm, kể cả lỗi/partial. Không dùng
result validation RTX cũ để đổi ID hay tạo output public. Không hứa FP16 T4 bằng
BF16 RTX hoặc đạt lại điểm fullval RTX; public run này chưa có GPU result.

Nếu sau này chuẩn bị nộp, dùng luồng submission riêng từ source commit sạch và
prepare-submission/preflight trước upload bởi nhóm trưởng. Generator hỗ trợ
`--run-mode submission --experiments bge100`, tên file có suffix `_submission`,
không ghi đè notebook experiment; dirty source chỉ tạo preview và dừng trước network/GPU.
Không đổi cờ output experiment cũ để biến thành bài nộp.
