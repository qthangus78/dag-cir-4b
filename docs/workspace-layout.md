# Bố cục workspace sau dọn11/12/2026

## Điểm vào đang dùng

| Công việc | File |
| --- | --- |
| RTX6000 offline hiện hành: BGE50/100 + Qwen fullval | `kaggle/rtx6000_offline/cirr_bge_clipstral_qwen_hf.ipynb` |
| T4x2 online hiện hành: native/regularized DAG3seed + Qwen | `kaggle/t4x2_online/cirr_native_residual_dag.ipynb` |
| Người dùng chạy test/đóng gói code mới v4 | `kaggle/prepare_next_runs.ps1` → `outputs/next_kaggle_prepare_<timestamp>/bge_depth_v4/cirr_code.zip` |
| Code v3 của pilot đã chạy, giữ nguyên | `outputs/rtx6000_offline/ensemble_v3/cirr_code.zip` |
| Clipstral/OpenCV lịch sử, không cần cho run mới | `outputs/rtx6000_offline/ensemble_extra_v1/cirr_ensemble_extra.zip` |

Hướng dẫn hiện hành: [hai run tiếp theo](kaggle-next-runs.md). Hai notebook giữ tên file cũ
nhưng đã đổi nội dung theo ADR0021; bản bytes trước đổi được backup theo hash trong
`outputs/notebook_versions/`. Generator hiện hành `kaggle/shared/build_next_notebooks.py`.

`src/`, `scripts/`, `configs/`, `tests/` là source cần giữ. `docs/decisions/`,
`docs/experiments/` và `docs/reference/` là bằng chứng/phương pháp, không phải cache.
`data/`, weights, checkpoint, environment và `.cs419/` được giữ riêng; không đưa lên Git.

Sau reviewNewIdeas, v3 thêm candidate-pools vào notebook RTX hiện có; v2 vẫn giữ làm
bundle lịch sử. Giữ hai notebook hoạt động; source/notebook cũ trước cập nhật nằm
trong `outputs/new_ideas_20261211/before_update.zip`.

## Những gì đã dọn

- Cache Python trong source/test/app/Kaggle, không đụng environment.
- Sáu notebook cũ ở gốc `kaggle/` và notebook T4 ensemble đã bị thay thế.
- Log/smoke test và bundle code lịch sử rải trong `outputs/`, gom vào một ZIP.
- Các bộ upload đã giải nén trùng ZIP, chỉ bỏ bản giải nén sau so từng byte;
  file nhỏ khác ZIP gốc được sao lưu riêng. Giữ nguyên ZIP có weights/data.

Gói lịch sử: `outputs/cleanup_20261211/historical_files.zip`.
Danh mục nguồn/đích/checksum: `outputs/cleanup_20261211/deletion_plan.json`.
Biên bản thao tác: `outputs/cleanup_20261211/execution.json`.

Trong ZIP, `files/<đường dẫn cũ>` giữ notebook/log/bundle đã gom; `before_edit/` giữ
bản source/hướng dẫn trước sửa. Với file trùng một ZIP lớn, danh mục chỉ ra `archive`
và `entry` của ZIP gốc còn nguyên. Khi cần phục hồi, lấy đúng entry về đường dẫn cũ;
không chạy reset/clean cả repo. Cache Python có thể tự tạo lại, không cần phục hồi.

Kết quả gốc trong `kaggle_results/`, các run local có bằng chứng thực nghiệm,
checkpoint và weights được giữ. Notebook RTX6000/T4 đang dùng và ZIP upload không đổi byte.
Không có model/train/download/upload/commit trong lượt dọn này.

## Tái lập notebook lịch sử khi cần

Các generator được giữ để không mất protocol và kiểm thử:

```powershell
python kaggle/build_teacher_notebooks.py
python kaggle/build_student_notebook.py
python kaggle/build_full_val_notebook.py
python kaggle/build_vllm_notebook.py
```

Chúng xuất file vào `outputs/legacy_notebooks/` (ignored), không tạo lại notebook cũ
ở gốc `kaggle/`. Đây chỉ là tạo file; không chạy model. Bản trong ZIP lịch sử giữ
nguyên byte lúc chạy cũ; bản regenerate phản ánh source hiện tại. Không coi hai bản
là cùng provenance khi source đã thay đổi. vLLM vẫn chưa có runtime offline hoàn chỉnh.

Không tự chạy lại teacher/student đã hoàn tất chỉ vì còn generator. Mỗi notebook
thử nghiệm mới vẫn cần protocol, audit và kết quả GPU thật trước khi kết luận.
