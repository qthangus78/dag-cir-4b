# 0002. Chế độ nghiêm ngặt cho model fallback và guard PinPoint 3 lớp

- **Trạng thái:** Đã chấp nhận
- **Ngày:** 2026-11-24
- **Yêu cầu liên quan:** CR-06, DR-02

## Bối cảnh

Có hai lỗ hổng được phát hiện khi đối chiếu code với yêu cầu:

1. Khi thiếu `torch` hoặc weights, pipeline **âm thầm** chạy model dự phòng `lightweight_local`. Audit lúc đó vẫn ghi tên model trong config. Kết quả trông như hợp lệ, nhưng không đến từ phương pháp mô tả trong báo cáo (CR-06). Thiếu checkpoint DAG-CIR head cũng âm thầm chuyển sang cách ghép giải tích không cần train.
2. `DatasetSplitGuard` chỉ chặn PinPoint theo **tên** thư mục, nên đổi tên hoặc đóng gói lại dữ liệu là lách được (DR-02).

## Quyết định

**Fallback**
- `AutonomousCIRPipeline` liệt kê mọi thành phần đang chạy bản dự phòng trong `fallback_components`. Danh sách này được ghi vào diagnostics dưới `model_mode` (`fallback_mode`, `valid_for_submission`), và audit ghi tên model **thực sự chạy**.
- `allow_local_fallback=False` (mặc định của `run_retrieval.py` và `build_index.py`) ném `FallbackModelError`. Cờ `--allow-fallback` chỉ để debug. Khi dùng cờ này, zip bị đổi tên thành `*.FALLBACK_DO_NOT_SUBMIT.zip`.
- Index ghi `backbone_model`. Nạp index build bằng backbone khác sẽ báo lỗi.
- `train_dag_head.py` không bao giờ train trên backbone fallback.

**Guard PinPoint**
- Lớp 1: token trên tên và trên đường dẫn đã resolve (đi theo symlink/junction).
- Lớp 2: `PinPointEvalDataset` ghi file đánh dấu `.cs419_eval_only` vào thư mục gốc. Guard tìm file này ở thư mục train, các thư mục cha và các thư mục con trực tiếp.
- Lớp 3: `PinPointEvalDataset` lưu hash ID ảnh corpus vào `.cs419/eval_only_registry.json`. `CIRRDataset(for_training=True)` từ chối nếu số ID trùng vượt `max(10, 1% corpus train)`.
- **Cập nhật 2026-12-24:** chỉ cần trùng một ID là từ chối. Guard bỏ tiền tố nguồn như `fashioniq:` trước khi so. Registry hỏng thì dừng. Registry thiếu hoặc dưới 100.000 ID thì chỉ cảnh báo, vì Kaggle và máy mới clone không có registry PinPoint. Lý do: ngưỡng cũ để lọt 317 ảnh PinPoint trong corpus 31.731 ảnh, còn ID có tiền tố thì không bao giờ bị phát hiện.

## Hệ quả

- Không còn tạo nhầm được submission từ model dự phòng. Muốn chạy debug trên laptop không có GPU phải chủ động thêm `--allow-fallback`.
- Muốn nộp bản head chưa train thì đặt `checkpoint_path: null` một cách tường minh và mô tả đúng trong báo cáo.
- Lớp 2 và 3 chỉ có hiệu lực sau khi PinPoint được nạp ít nhất một lần trên máy. Vì vậy phải chạy `python -m src.data.pinpoint_dataset data/pinpoint` ngay sau khi tải.
- Lớp 3 so khớp theo ID (tên file không có đuôi). Nếu ai đó đổi tên từng file ảnh thì vẫn lọt; khi đó chỉ còn kỷ luật nhóm và review của `compliance-auditor`.
