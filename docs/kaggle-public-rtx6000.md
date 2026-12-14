# BGE100 + Qwen public để nộp — RTX PRO6000 Internet OFF

**Đã có kết quả chạy thật:** [review public ngày11/12](experiments/2026-12-11-public-bge100-rtx6000-submission-review.md).
ZIP đã qua preflight cục bộ4181query/50ID, source sạch629404b; Overall local0,69560,
chưa là điểm Codabench. Calibration chọn256, inference0OOM; không cần chạy lại cùng job.

Notebook/source generator: `kaggle/shared/build_public_rtx6000_notebook.py`.
Config: `configs/kaggle/public_bge100_rtx6000.yaml`, phương pháp theo ADR0024.
Chỉ inference pretrained, full4181query/2297ảnh public, output50; không train/PinPoint.

## 1. Người dùng chạy test trước

Tại `C:/Users/ADMIN/Desktop/dag-cir-4b`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\kaggle\prepare_public_rtx6000.ps1 -Stage Test
```

Script chỉ sinh notebook/source nhúng và unittest. Log:
`outputs/public_rtx_prepare_<timestamp>/prepare.log`. Không chạy model/install/download,
không commit/đóng gói upload/nộp bài. Nếu lỗi, giữ log và báo agent kiểm.
Notebook preview ở `outputs/public_rtx6000_submission/cirr_public_bge100_qwen_rtx6000_submission.ipynb`.

## 2. Chốt source rồi tạo đúng cặp notebook/code

Theo `.agents/rules/submission.md` và skill prepare-submission, output nộp phải sinh từ
source commit sạch. Sau khi test PASS, **bạn review và commit các thay đổi đã chọn**;
không dùng `git add .` thiếu kiểm soát, không commit data/outputs/weights hoặc bỏ thay đổi
người khác chỉ để làm sạch. Các notebook golden nhúng source do Stage Test cập nhật cũng
cần được review. `git status --porcelain --untracked-files=all` phải rỗng trước Stage Package.
Nếu còn thay đổi cần giữ ngoài commit, xử lý riêng theo quyết định của bạn; agent không reset/clean/stash.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\kaggle\prepare_public_rtx6000.ps1 -Stage Package
```

Stage Package không sửa source/golden notebook, không chạy GPU, không commit hay upload.
Nó tạo thư mục mới `outputs/public_rtx_prepare_<timestamp>/upload/` chứa:

- **`cirr_code.zip`**: source/publicCSV/manifest cho Dataset code mới.
- **`cirr_public_bge100_qwen_rtx6000_submission.ipynb`**: bản READY_SUBMISSION đi cùng ZIP.

Dùng **hai file trong cùng thư mục upload**, không dùng preview hay code v4 validation
cũ. Source thay đổi sau đóng gói thì tạo Stage Package mới từ checkout sạch; không ghi đè ZIP cũ.
Nếu chưa commit sạch, script dừng trước đóng gói; không cần bật GPU để thử preview.

## 3. Kaggle

1. Import notebook READY_SUBMISSION từ thư mục upload ở trên.
2. Chọn **RTX PRO6000 96GB, Internet OFF**.
3. Upload `cirr_code.zip` vào một Dataset code mới/cập nhật version. Add Input tổng4Dataset:
   **code public mới**, `cirr-dataset`, `teacher-deps`, `cirr-runtime` cũ.
   Gỡ code validation cũ khỏi Inputs để locator chỉ thấy một component cirr-code.
   Không cần Clipstral extra hoặc weights/deps mới; không tải gì trên RTX.
4. Run All. Public CSV chính thức nằm trong code ZIP, không chứa ảnh/train-data.zip.
   Public ZIP được lưu dạng **public_inputs.b64** trong code Dataset để tránh bị xử lý
   như ZIP lồng khi import Dataset. Runtime giải mã nguyên byte vào thư mục writable,
   kiểm SHA256 ZIP gốc rồi mới đọc CSV. Không repack hoặc bỏ checksum.
   Ảnh đọc từ CIRR Input theo location public và kiểm checksum; không tái sử dụng ranking RTX cũ.

Nếu bundle cũ báo thiếu `public_inputs.zip` ngay trong cell verify, chưa có model chạy.
Không bỏ verify hoặc sửa manifest trong Kaggle. Chạy lại Stage Test với bản sửa,
chốt source sạch rồi Stage Package, cập nhật code Dataset bằng ZIP mới và import đúng
notebook cùng thư mục upload. Giữ3Input CIRR/deps/runtime cũ; chỉ thay code/metadata.

## 4. Hiệu năng

Giữ BF16/model/prompt/pixel/fusion như run RTX trước. BGE gallerybatch128,8CPUthreads,
unload trước Qwen; một scorer trên GPU0, mixed-query418.100cặp. Probe128/256/512/768/1024
chọn cặp/s tốt nhất với allocated≤86GiB/free≥6GiB. 512 đã chạy thành công;768/1024 chưa đo,
có thể bị loại do memory/OOM hoặc chậm hơn. Không ép chọn batch lớn nhất.

Mỗi size probe lấy cặp trải đều toàn public theo vị trí, không dùng nhãn; thứ tự
inference thực giữ nguyên. Không chỉ benchmark prefix vài query.

Run trước rerank mất4giờ10phút51s,27,78cặp/s; đó là tham chiếu, không cam kết thời gian
public mới. Public IDs/query order và batch mới có thể đổi kết quả floating-point.
Log trực tiếp: phase, gallery/query/pair counters/tổng, batch thử/chọn, OOM, tốc độ/ETA,
allocated/reserved/free. Calibration/load/warmup/indexing riêng inference; không suy
GPU đã bão hòa hoặc memory leak chỉ từ reserved. Không đổi resolution/prompt để lấp VRAM.
OOM inference chỉ chia batch; batch1 lỗi phải dừng; chưa hỗ trợ resume.

## 5. Lấy file để kiểm trước nộp

Cell cuối cung cấp **ZIP tổng results/logs** và **ZIP submission riêng** tên
`public_bge100_rtx6000_<run>_bge100_qwen_submission.zip`. Bên trong ZIP submission
chỉ `submission.csv`; không nộp ZIP tổng. Diagnostics bên trong results/submissions/bge100_qwen
phải có exact audit2.555.148.545param, valid_for_submission:true và source commit sạch.

Đặt ZIP tổng và ZIP submission vào `kaggle_results/`, báo agent kiểm trước upload.
Kiểm comparison complete/query_count4181/unique_pairs418100, đúng phase CSV và checksum;
nhóm trưởng xác nhận phase Codabench đang mở rồi mới nộp ZIP đã kiểm. Notebook không
đăng nhập hay tự upload. Điểm thật chỉ ghi sau khi máy chủ trả; local_public_metrics.json
chỉ là chấm CIRR val sau inference. Không đổi cờ kết quả validation/experiment cũ để nộp.
