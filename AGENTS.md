# AGENTS.md

Hướng dẫn chung cho các trợ lý lập trình trong repo.
Tổng quan cho người đọc: `README.md`. Yêu cầu đầy đủ kèm mã yêu cầu: `docs/requirements.md`.

## Dự án

Đồ án cuối kỳ CS419 (Information Retrieval, Fall 2026): **Composed Image Retrieval (CIR)**.
Input: 1..N ảnh tham chiếu + một câu mô tả thay đổi. Output: K ID ảnh (1 ≤ K ≤ 50), xếp giảm dần theo độ liên quan.
Train và public test trên **CIRR**. Điểm chung cuộc chấm trên private test **PinPoint** (ẩn) qua Codabench.
Hệ thống `DAG-CIR-4B`: backbone open-weight + DAG-CIR head tự train (stage 1, FAISS) → VLM reranker có cổng bất định (stage 2) → trộn điểm.
Xem kiến trúc, lý do thiết kế và ngân sách tham số trong `docs/team-masterplan.md`. Xem phân công, lịch thí nghiệm và mốc nộp trong `docs/three-week-execution-plan.md`.

## Luật thi: tuyệt đối không vi phạm

Vi phạm có thể khiến cả đồ án bị 0 điểm. Nếu một yêu cầu buộc phải phá luật, hãy dừng lại và báo người dùng. Không tìm cách lách.

1. **Không train hay fine-tune trên PinPoint** (DR-02), kể cả dò hyperparameter bằng nhãn PinPoint. Mọi entry point train phải gọi `DatasetSplitGuard.assert_trainable`, và loader train phải gọi `assert_no_eval_overlap` (`src/data/schemas.py`).
2. **Tổng tham số ≤ 4B** cho mọi mô hình neural trong pipeline cuối (CR-03). Mô hình mới phải đăng ký với `PipelineComplianceAuditor` (`src/models/param_auditor.py`).
3. **Chỉ dùng mô hình open-source, open-weight; cấm API AI độc quyền** (CR-01, CR-02). Không thêm `openai`, `anthropic`, `google.generativeai` hay SDK tương tự vào luồng inference hoặc `requirements.txt`.
4. **Inference tự động 100%** (CR-04, CR-05). Không sửa tay từng truy vấn, không prompt viết tay, không bước tương tác trong `scripts/run_retrieval.py`.
5. **Dataset ngoài**: chỉ dùng dataset công khai, có license hợp lệ, và khai báo từng cái trong `docs/report/README.md` (DR-04).

## Cài đặt và lệnh (PowerShell, Windows; Python 3.13)

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m unittest discover -s tests -v       # unit test: chạy trước mỗi commit
python scripts/run_demo_check.py              # smoke test end-to-end trên CPU với data/demo_benchmark
uvicorn app.server:app --host 127.0.0.1 --port 8000   # web demo (bonus)
python -m src.data.pinpoint_dataset data/pinpoint     # chạy 1 lần ngay sau khi tải PinPoint
```

Lệnh train, index, retrieval đầy đủ tham số: `README.md` §3.

## Cấu trúc

- `src/` thư viện: `data/`, `models/`, `indexing/`, `pipeline/`, `training/`, `evaluation/`, `submission/`
- `scripts/` CLI. `configs/` YAML. Pipeline phát triển chính trên Kaggle là WeMM Query V2-D + Reranker LoRA V12-D, một lượt truy hồi với 80 ảnh theo [ADR 0037](docs/decisions/0037-wemm-v2d-v12d.md) và [ADR 0038](docs/decisions/0038-second-round-v12d.md). Ngân sách suy luận gồm cả mô hình dựng index theo [ADR 0027](docs/decisions/0027-wemm-v10.md). Nguồn câu, nhãn train do AI hỗ trợ vẫn chờ TA xác nhận. `wemm_v10.yaml` là cấu hình đối chứng trên Kaggle. Dựng index, truy hồi và demo mặc định dùng `shared_qwen_huy_phuc.yaml`, truy hồi với `--phase all`. Nhánh Shared Qwen + V10 dùng `shared_qwen_lora_v10.yaml` và adapter trong `checkpoints/reranker_lora_v10/` (README §3). Train DAG head dùng `default_4b_pipeline.yaml` của nhánh BGE.
- `app/` web demo FastAPI. `tests/` bộ unittest
- `docs/` tri thức dự án. Bản đồ ở `docs/README.md`
- Sinh ra khi chạy, không commit: `data/CIRR/`, `data/pinpoint/`, `checkpoints/`, `artifacts/`, `outputs/`, `kaggle/cir_labels.ipynb`, `.cs419/`

## Quy ước

- Python: `from __future__ import annotations`, type hint đầy đủ, `@dataclass(slots=True)` cho bản ghi. Viết theo style của code xung quanh.
- Các con số tinh chỉnh để trong `configs/*.yaml`, không hard-code trong `src/`.
- Test dùng `unittest` của thư viện chuẩn (không dùng pytest). Metric, guard, exporter mới đều phải có test trong `tests/`.
- Code, comment và tên biến viết tiếng Anh. Tài liệu trong `docs/` và file hướng dẫn agent viết tiếng Việt.
- Giữ cho đường fallback trên CPU luôn chạy được, vì test và `run_demo_check.py` cần nó.

## Nhiệm vụ ghi tài liệu

- **Chạy thí nghiệm** → thêm một file theo mẫu vào `docs/experiments/`.
- **Đổi bộ model, ngân sách tham số hoặc cách hiểu một luật** → viết ADR trong `docs/decisions/`.
- **Nộp Codabench** → ghi vào `docs/submissions/log.md` (số lần nộp có giới hạn, chỉ dùng tài khoản nhóm trưởng).
- **Đổi CLI hoặc cách cài đặt** → cập nhật `README.md` (TA tái lập kết quả từ đó, RR-10).
- **Có câu trả lời cho câu hỏi mở** (`docs/requirements.md` §11) → ghi vào bảng đó.

## Quy trình làm việc

Đọc quy tắc tương ứng trước khi sửa hoặc review. Hai thư mục `.agents/` và `.claude/` dùng chung nội dung cho rules, skills và checklist. Khi sửa một tệp chung, cập nhật cả hai bản. Giữ cấu hình riêng của từng công cụ.

| Phạm vi | Rule |
| --- | --- |
| `src/training/`, `src/data/`, script train hoặc chọn tham số | [Train và dữ liệu](.agents/rules/training-data.md) |
| `src/models/`, `src/pipeline/`, `configs/`, `requirements.txt`, script build index | [Model và ngân sách](.agents/rules/models-and-budget.md) |
| `src/evaluation/`, `tests/`, script đo metric hoặc profiling | [Đánh giá và profiling](.agents/rules/evaluation.md) |
| `src/submission/`, `scripts/run_retrieval.py`, `scripts/check_retrieval_export.py` | [Inference và submission](.agents/rules/submission.md) |

- Sau mỗi lần chạy thí nghiệm, dùng [`log-experiment`](.agents/skills/log-experiment/SKILL.md) để lưu kết quả. Khi được yêu cầu chuẩn bị nộp hoặc ghi nhận lần nộp Codabench, dùng [`prepare-submission`](.agents/skills/prepare-submission/SKILL.md).
- Giao cho subagent `compliance-auditor` rà luật trước khi bàn giao thay đổi trong `src/models/`, `src/training/`, `src/data/`, `src/pipeline/`, `src/submission/`, `configs/` hoặc `scripts/`. Nếu phiên hiện tại thiếu công cụ subagent, áp dụng [cùng checklist](.agents/agents/compliance-auditor.md) trực tiếp.
- Trước khi thêm, đổi hoặc thay kích thước model, lập kế hoạch kiểm tra ngân sách 4B và ghi ADR.
- Trả lời bằng tiếng Việt. Ưu tiên PowerShell khi hướng dẫn chạy lệnh trên Windows.

## Lưu ý dễ sai

- **Model dự phòng (fallback):** khi thiếu `torch` hoặc weights, `AutonomousCIRPipeline` có thể chạy bằng `lightweight_local`.
  - `scripts/run_retrieval.py` và `scripts/build_index.py` mặc định chạy **nghiêm ngặt** và báo `FallbackModelError`.
  - `--allow-fallback` chỉ dùng để debug. Khi đó zip bị đổi tên thành `*.FALLBACK_DO_NOT_SUBMIT.zip`, diagnostics ghi `model_mode.fallback_mode: true`.
  - Thiếu checkpoint DAG-CIR head cũng tính là fallback. Muốn chạy head không train thì đặt `checkpoint_path: null` một cách tường minh.
- **Index phải khớp backbone:** index ghi lại `backbone_model`. Nạp index build bằng backbone khác sẽ báo lỗi, khi đó cần build lại.
- **Guard PinPoint có 3 lớp:** tên/đường dẫn, file đánh dấu `.cs419_eval_only`, registry ID ảnh trong `.cs419/`. Lớp 2 và 3 chỉ có hiệu lực **sau khi PinPoint được nạp ít nhất một lần** trên máy đó, nên phải chạy lệnh đăng ký ở trên ngay sau khi tải về.
- CIRR `test1` không có nhãn công khai. Đo cục bộ trên `val`.
- Slide 9 xác nhận định dạng Training – Public Test. Dùng `--queries-csv` với `queries.csv` của phase để preflight theo README §3. Hàng CSV có thể dùng `[]` khi danh sách ảnh trống. Xem `docs/requirements.md` §11, Q1 và Q4 về quy cách Private Test và cách đối chiếu ID của từng phase.
- Báo cáo độ trễ và bộ nhớ đỉnh theo truy vấn **tách riêng** khỏi chi phí indexing offline (RR-05, RR-06). Dùng `SystemProfiler` và `index_metadata.json`.
- Trên Windows, khi chuyển hướng output (`> log.txt`) cần đặt `$env:PYTHONIOENCODING = "utf-8"`. Nếu không, ký tự `≤` sẽ gây `UnicodeEncodeError`.

## Git

- Commit message: thể mệnh lệnh, dòng tiêu đề ≤ 72 ký tự, có thể thêm tiền tố phạm vi (vd `models: add SigLIP2 branch`).
- Không commit dataset, checkpoint, `.env`, `.cs419/` hay file `*.local.*`.
- Chạy unit test và `run_demo_check.py` trước khi push.
