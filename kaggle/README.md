# Notebook Kaggle theo môi trường

**T4 hiện hành:** [public pretrained≤4B](../docs/kaggle-public-pretrained.md), ba notebook
ở `outputs/kaggle_public_notebooks/`, không train/fine-tune. Gắn Input cirr_dataset đã có.
CSV public nhúng đúng gói người dùng cung cấp; xuất từng ZIP để nhóm trưởng nộp Codabench.
Các đường dẫn residual T4 trong bảng dưới giữ làm lịch sử, không phải job ưu tiên hiện tại.

| Thư mục | GPU / mạng | Điểm vào mới |
| --- | --- | --- |
| [rtx6000_offline](rtx6000_offline/README.md) | RTX PRO6000 96GB, Internet OFF | BGE50/BGE100 + Qwen HF fullval; shared scores, không Clipstral |
| [t4x2_online](t4x2_online/README.md) | T4 x2, Internet ON | Input cirr-dataset đã có; native/regularized DAG3seed + Qwen HF, pilot128 |
| `shared/` | Dùng chung | Generator/bootstrap riêng từng thí nghiệm; dependency offline |

Hai notebook hoạt động: `rtx6000_offline/cirr_bge_clipstral_qwen_hf.ipynb` và
`t4x2_online/cirr_native_residual_dag.ipynb`. Config tương ứng trong `configs/kaggle/`.
**Hướng dẫn hiện hành:** [hai run tiếp theo](../docs/kaggle-next-runs.md).
Tên file notebook giữ để không thêm entry point; nội dung đã đổi. Sinh lại bằng
`python kaggle/shared/build_next_notebooks.py`; bản trước được backup theo hash
dưới `outputs/notebook_versions/`. Bạn chạy test/đóng gói bằng `prepare_next_runs.ps1`.
Các protocol [ensemble](../docs/kaggle-ensemble.md)/[DAG stage1](../docs/kaggle-native-residual.md)
giữ làm lịch sử và giải thích nguồn thí nghiệm.

Notebook teacher, student, BGE fullval, vLLM và ensemble T4 cũ đã được gom vào ZIP lịch sử;
xem [bố cục workspace](../docs/workspace-layout.md). Giữ generator để tái lập khi cần:
`build_teacher_notebooks.py`, `build_student_notebook.py`, `build_full_val_notebook.py`,
`build_vllm_notebook.py` đều xuất vào `outputs/legacy_notebooks/`, không thêm notebook vào gốc.
Không dùng vLLM cũ như bản RTX6000 offline đã hoàn chỉnh.

Kết quả Kaggle gốc, checkpoint và ZIP upload đang dùng được giữ. Chỉ xóa bản giải nén
trùng sau kiểm nội dung với ZIP; log/bundle cũ được gom có manifest và đường dẫn khôi phục.
