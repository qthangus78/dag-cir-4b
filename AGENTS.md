# AGENTS.md

Hướng dẫn cho AI coding agent làm việc trong repo này (Claude Code, Codex, Cursor, Copilot, Gemini CLI, ...).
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
3. **Chỉ dùng mô hình open-source, open-weight; cấm gọi API AI độc quyền** (CR-01, CR-02). **Cho phép vLLM chạy local**, kể cả SDK như `openai`/`anthropic` được cài hoặc import do dependency hay giao thức tương thích; việc có SDK không tự nó là vi phạm. Không gửi query/ảnh tới dịch vụ AI độc quyền, không dùng cloud fallback. Nếu inference qua HTTP/SDK, phải kiểm endpoint local loopback bằng auditor trước khi tạo client/gọi; model weights và xử lý neural phải ở local. Tải weights/package công khai vẫn được phép. Xem [ADR0016](docs/decisions/0016-local-vllm-and-sdk-policy.md).
4. **Inference tự động 100%** (CR-04, CR-05). Không sửa tay từng truy vấn, không prompt viết tay, không bước tương tác trong `scripts/run_retrieval.py`.
5. **Kết quả nộp phải đến từ đúng phương pháp mô tả trong báo cáo** (CR-06). Không bao giờ nộp output có `model_mode.valid_for_submission: false`.
6. **Dataset ngoài**: chỉ dùng dataset công khai, có license hợp lệ, và khai báo từng cái trong `docs/report/README.md` (DR-04).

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
- `scripts/` CLI. `configs/` YAML (`default_4b_pipeline.yaml` là config chính)
- `app/` web demo FastAPI. `tests/` bộ unittest
- `docs/` tri thức dự án. Bản đồ ở `docs/README.md`
- Sinh ra khi chạy, không commit: `data/CIRR/`, `data/pinpoint/`, `checkpoints/`, `artifacts/`, `outputs/` (trừ `outputs/demo_verification/`), `.cs419/`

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

## Quy trình cho Codex

### Chạy lệnh PowerShell/CMD

- **Lệnh quan trọng hoặc tốn thời gian/tài nguyên phải để người dùng chạy.** Ví dụ: chạy model/train/index/benchmark, bộ test đầy đủ, script kiểm chứng dài, cài dependencies, tải weights/dữ liệu, đóng gói bundle lớn, xóa/di chuyển hàng loạt, commit/push/upload/nộp bài. Đánh giá theo tác động thực tế, không theo độ dài câu lệnh.
- Agent chuẩn bị lệnh có thể copy chạy, ghi rõ thư mục làm việc, mục đích và đường dẫn log/output cần trả lại; sau đó chờ người dùng báo kết quả hoặc yêu cầu kiểm tra. Không tự chạy hoặc tự retry các lệnh này để chờ kết quả, nhằm tránh lãng phí usage.
- Agent được tự chạy lệnh **ngắn, ít tác động** để đọc file, tìm kiếm, liệt kê thư mục, xem Git status/diff hoặc kiểm tra nhanh. Không chia một tác vụ quan trọng thành nhiều lệnh ngắn để tự thực hiện.
- Agent vẫn có thể sửa code/tài liệu trong phạm vi đã được giao. Yêu cầu chạy test trước commit/push vẫn áp dụng; với lệnh quan trọng, chuẩn bị cho người dùng chạy và kiểm kết quả trước khi tiếp tục bước phụ thuộc.

### Rule theo phạm vi

Đọc rule tương ứng trong `.agents/rules/` trước khi sửa hoặc review phần liên quan.

| Phạm vi | Rule |
| --- | --- |
| `src/training/`, `src/data/`, script train hoặc chọn tham số | [Train và dữ liệu](.agents/rules/training-data.md) |
| `src/models/`, `src/pipeline/`, `configs/`, `requirements.txt`, script build index | [Model và ngân sách](.agents/rules/models-and-budget.md) |
| `src/evaluation/`, `tests/`, script đo metric hoặc profiling | [Đánh giá và profiling](.agents/rules/evaluation.md) |
| Notebook/script nhắm RTX PRO6000 96GB | [Tận dụng hiệu năng RTX6000](.agents/rules/rtx6000-performance.md) |
| `src/submission/`, `scripts/run_retrieval.py`, `scripts/check_retrieval_export.py` | [Inference và submission](.agents/rules/submission.md) |

- Sau mỗi lần chạy thí nghiệm, dùng [`$log-experiment`](.agents/skills/log-experiment/SKILL.md) để lưu kết quả. Khi được yêu cầu chuẩn bị nộp hoặc ghi nhận lần nộp Codabench, dùng [`$prepare-submission`](.agents/skills/prepare-submission/SKILL.md).
- Khi người dùng muốn đổi session hoặc cần prompt tiếp tục, dùng [`$handoff-session`](.agents/skills/handoff-session/SKILL.md) để lưu trạng thái có dẫn chứng vào `docs/handoffs/`, cập nhật con trỏ `LATEST.md` và trả prompt để sao chép sang Codex mới.
- Giao cho subagent `compliance-auditor` rà luật trước khi bàn giao thay đổi trong `src/models/`, `src/training/`, `src/data/`, `src/pipeline/`, `src/submission/`, `configs/` hoặc `scripts/`. Nếu phiên hiện tại thiếu công cụ subagent, áp dụng [cùng checklist](.agents/agents/compliance-auditor.md) trực tiếp.

## Lưu ý dễ sai

- **Model dự phòng (fallback):** khi thiếu `torch` hoặc weights, `AutonomousCIRPipeline` có thể chạy bằng `lightweight_local`.
  - `scripts/run_retrieval.py` và `scripts/build_index.py` mặc định chạy **nghiêm ngặt** và báo `FallbackModelError`.
  - `--allow-fallback` chỉ dùng để debug. Khi đó zip bị đổi tên thành `*.FALLBACK_DO_NOT_SUBMIT.zip`, diagnostics ghi `model_mode.fallback_mode: true`.
  - Thiếu checkpoint DAG-CIR head cũng tính là fallback. Muốn chạy head không train thì đặt `checkpoint_path: null` một cách tường minh.
- **Index phải khớp backbone:** index ghi lại `backbone_model`. Nạp index build bằng backbone khác sẽ báo lỗi, khi đó cần build lại.
- **Guard PinPoint có 3 lớp:** tên/đường dẫn, file đánh dấu `.cs419_eval_only`, registry ID ảnh trong `.cs419/`. Lớp 2 và 3 chỉ có hiệu lực **sau khi PinPoint được nạp ít nhất một lần** trên máy đó, nên phải chạy lệnh đăng ký ở trên ngay sau khi tải về.
- CIRR `test1` không có nhãn công khai. Đo cục bộ trên `val`.
- Slide 9 xác nhận định dạng Training – Public Test. Dùng `--queries-csv` với `queries.csv` của phase để preflight theo README §3. Hàng CSV có thể dùng `[]` khi danh sách ảnh trống. Xem `docs/requirements.md` §11, Q1 và Q6 về quy cách Private Test và cách đối chiếu ID của từng phase.
- Báo cáo độ trễ và bộ nhớ đỉnh theo truy vấn **tách riêng** khỏi chi phí indexing offline (RR-05, RR-06). Dùng `SystemProfiler` và `index_metadata.json`.
- Trên Windows, khi chuyển hướng output (`> log.txt`) cần đặt `$env:PYTHONIOENCODING = "utf-8"`. Nếu không, ký tự `≤` sẽ gây `UnicodeEncodeError`.
- **Notebook phải có log tiến độ trực tiếp:** hiển thị batch calibration thử/chọn, ảnh gallery, query/cặp rerank đã xử lý/tổng, tốc độ/ETA và VRAM. Tee stdout qua mọi tầng subprocess ra cell đồng thời lưu file, không chỉ báo heartbeat. Xem rule RTX6000 để phân biệt ảnh duy nhất và ảnh lặp.

## Git

- Commit message: thể mệnh lệnh, dòng tiêu đề ≤ 72 ký tự, có thể thêm tiền tố phạm vi (vd `models: add SigLIP2 branch`).
- Không commit dataset, checkpoint, `.env`, `.cs419/` hay file `*.local.*`.
- Chạy unit test và `run_demo_check.py` trước khi push.

## Kaggle: giới hạn Internet theo tài khoản

- RTX PRO 6000 96 GB: bắt buộc Internet OFF theo giới hạn tài khoản của người dùng. Mọi notebook phải cài dependencies và đọc weights từ Input Dataset; không đề nghị bật Internet trên GPU này.
- T4 x2: được bật Internet, có thể tải package/weights bình thường.
- Chuẩn bị dependencies offline ở một session có Internet riêng (ví dụ T4 x2); kiểm đủ wheel Linux/Python/CUDA và checksum trước khi chuyển sang RTX6000. Không mặc định wheel build cho T4 tương thích Blackwell.
