# docs/

Tri thức dự án cho cả người và coding agent. Hướng dẫn cho agent nằm ở `../AGENTS.md`.

| Đường dẫn | Mục đích | Cập nhật khi |
| :--- | :--- | :--- |
| [onboarding.md](onboarding.md) | Hướng dẫn đọc hiểu cho thành viên mới: lộ trình đọc, luồng xử lý một truy vấn, bản đồ code, trạng thái thật so với kế hoạch, việc cần làm, kiến thức cần học | Trạng thái dự án hoặc kiến trúc thay đổi đáng kể |
| [requirements.md](requirements.md) | Đặc tả yêu cầu từ PDF của môn, có mã (FR/DR/CR/EV/SR/RR), câu hỏi mở và ma trận truy vết | TA trả lời câu hỏi, hoặc môn học thông báo thay đổi |
| [team-masterplan.md](team-masterplan.md) | Kiến trúc `DAG-CIR-4B`, ngân sách tham số và ý tưởng đối chứng | Kiến trúc hoặc ngân sách tham số thay đổi |
| [three-week-execution-plan.md](three-week-execution-plan.md) | Phân công 5 người, kế hoạch thực nghiệm, kiểm chứng và các mốc nộp | Phân công hoặc mốc thực hiện thay đổi |
| [decisions/](decisions/) | Architecture Decision Record (ADR): mỗi quyết định quan trọng một file | Thêm, đổi hay thay kích thước model; diễn giải lại một luật |
| [research/](research/) | Rà soát tài liệu, paper, repo SOTA và đề xuất áp dụng (chưa phải quyết định) | Sau mỗi đợt research. Đề xuất được chọn thì chuyển thành ADR |
| [Sinh dữ liệu CIRR offline trên Kaggle](research/cir-labeling-kaggle.md) | Mining S1, rerank Qwen8B, chấm Source-ID 32B, kiểm artifact và tiếp tục theo checkpoint | Đổi cohort, artifact, định dạng nhãn hoặc cách tiếp tục |
| [Chạy Shared Qwen trên PinPoint bằng Kaggle](handoff/pinpoint-kaggle-runbook.md) | Lưu gallery và index PinPoint trên Kaggle, chạy RTX ngoại tuyến, chấm điểm local qua khóa một phương pháp | Đổi notebook, khóa chấm điểm hoặc định dạng Private Test |
| [experiments/](experiments/) | Mỗi lần chạy thí nghiệm hoặc ablation một file, kèm bảng chỉ mục | Sau mỗi lần chạy có thể trích dẫn trong báo cáo |
| [submissions/log.md](submissions/log.md) | Mọi lần nộp Codabench: commit, config, điểm | Mỗi lần upload (số lần nộp có giới hạn) |
| [report/](report/) | Checklist báo cáo kỹ thuật, khai báo dataset ngoài và công cụ AI | Liên tục; hạn 31/12/2026 |
| [reference/](reference/) | Tài liệu gốc của môn (chỉ đọc) | Không bao giờ sửa |

Có thể dẫn mã yêu cầu (vd `CR-03`) trong commit, PR, ADR và báo cáo.
