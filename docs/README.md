# docs/

Tri thức dự án cho cả người và coding agent. Hướng dẫn cho agent nằm ở `../AGENTS.md`.

| Đường dẫn | Mục đích | Cập nhật khi |
| :--- | :--- | :--- |
| [handoffs/2026-12-10-retrieval-ideas-and-next-steps.md](handoffs/2026-12-10-retrieval-ideas-and-next-steps.md) | Bổ sung kết quả4pipeline local, cập nhật student đã chạy và ý tưởng nghiên cứu; [prompt Codex](handoffs/CODEX_RETRIEVAL_NEXT_SESSION_PROMPT.md) | Khi bàn giao hoặc chốt thử nghiệm retrieval mới |
| [handoffs/2026-12-10-session-handoff.md](handoffs/2026-12-10-session-handoff.md) | Bản chốt trạng thái, quyết định và kết quả teacher/student cho session tiếp theo; [prompt sao chép](handoffs/NEXT_SESSION_PROMPT.md) | Khi bàn giao session hoặc cập nhật kết luận đã kiểm chứng |
| [onboarding.md](onboarding.md) | Hướng dẫn đọc hiểu cho thành viên mới: lộ trình đọc, luồng xử lý một truy vấn, bản đồ code, trạng thái thật so với kế hoạch, việc cần làm, kiến thức cần học | Trạng thái dự án hoặc kiến trúc thay đổi đáng kể |
| [requirements.md](requirements.md) | Đặc tả yêu cầu từ PDF của môn, có mã (FR/DR/CR/EV/SR/RR), câu hỏi mở và ma trận truy vết | TA trả lời câu hỏi, hoặc môn học thông báo thay đổi |
| [team-masterplan.md](team-masterplan.md) | Kiến trúc `DAG-CIR-4B`, ngân sách tham số và ý tưởng đối chứng | Kiến trúc hoặc ngân sách tham số thay đổi |
| [offline-teacher-plan.md](offline-teacher-plan.md) | Đề xuất teacher lớn để xử lý CIRR train, pilot và giới hạn bằng chứng | Đổi teacher hoặc kết quả kiểm chứng |
| [teacher-benchmark.md](teacher-benchmark.md) | Chạy teacher 8B/32B theo GPU local/T4/RTX 6000 | Đổi runner hoặc kết quả đo |
| [teacher-group-audit.md](teacher-group-audit.md) | Manifest độc lập512 nhóm và batch dùng VRAM dư | Đổi chính sách audit hoặc profiling |
| [student-teacher-ablation.md](student-teacher-ablation.md) | Notebook so cặp student gốc/teacher trên CIRR val | Đổi protocol, inputs hoặc kết quả ablation |
| [kaggle-teacher-runbook.md](kaggle-teacher-runbook.md) | File upload và notebook cho RTX 6000 offline / T4 x2 online | Đổi bố trí assets hoặc bootstrap |
| [kaggle-components.md](kaggle-components.md) | Tách Dataset CIRR, code và weights cho Kaggle offline | Đổi cách đóng gói/chạy |
| [three-week-execution-plan.md](three-week-execution-plan.md) | Phân công 5 người, kế hoạch thực nghiệm, kiểm chứng và các mốc nộp | Phân công hoặc mốc thực hiện thay đổi |
| [decisions/](decisions/) | Architecture Decision Record (ADR): mỗi quyết định quan trọng một file | Thêm, đổi hay thay kích thước model; diễn giải lại một luật |
| [research/](research/) | Rà soát tài liệu, paper, repo SOTA và đề xuất áp dụng (chưa phải quyết định) | Sau mỗi đợt research. Đề xuất được chọn thì chuyển thành ADR |
| [experiments/](experiments/) | Mỗi lần chạy thí nghiệm hoặc ablation một file, kèm bảng chỉ mục | Sau mỗi lần chạy có thể trích dẫn trong báo cáo |
| [submissions/log.md](submissions/log.md) | Mọi lần nộp Codabench: commit, config, điểm | Mỗi lần upload (số lần nộp có giới hạn) |
| [report/](report/) | Checklist báo cáo kỹ thuật, khai báo dataset ngoài và công cụ AI | Liên tục; hạn 31/12/2026 |
| [reference/](reference/) | Tài liệu gốc của môn (chỉ đọc) | Không bao giờ sửa |

Có thể dẫn mã yêu cầu (vd `CR-03`) trong commit, PR, ADR và báo cáo.
