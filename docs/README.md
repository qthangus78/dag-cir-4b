# docs/

Tri thức dự án cho cả người và coding agent. Hướng dẫn cho agent nằm ở `../AGENTS.md`.

| Đường dẫn | Mục đích | Cập nhật khi |
| :--- | :--- | :--- |
| [kaggle-public-rtx6000.md](kaggle-public-rtx6000.md) | Public BGE100+Qwen BF16 offline RTX, policy96GB và ZIP submission từ source sạch | Khi test/đóng gói/chạy/review public RTX |
| [kaggle-public-bge100.md](kaggle-public-bge100.md) | Notebook riêng BGE100+Qwen HF full public T4x2; experiment, không train/commit | Khi chạy/review public BGE100 |
| [kaggle-public-pretrained.md](kaggle-public-pretrained.md) | T4 hiện hành: model gốc≤4B, full public CSV, ZIP Codabench từng phương pháp; không train | Khi tìm pipeline tiềm năng/nộp public |
| [kaggle-next-runs.md](kaggle-next-runs.md) | Hai notebook tiếp theo: RTX BGE50/100 fullval, T4 regularized residual + Qwen pilot; người dùng chạy test/package | Khi chạy hai phiên sau review11/12 |
| [research/2026-12-11-new-ideas-review.md](research/2026-12-11-new-ideas-review.md) | Review NewIdeas: sửa ngân sách/multi-image, thêm pool50/100 và fusion dùng chung cache | Khi chọn thử nghiệm sau hai notebook hiện tại |
| [workspace-layout.md](workspace-layout.md) | Hai workflow đang dùng, phân biệt source/assets/results và bản lịch sử sau dọn workspace | Khi dọn hoặc tìm file đã gom |
| [kaggle-native-residual.md](kaggle-native-residual.md) | Protocol stage1 T4 λ0/λ1 đã đo3seed/fullval, CI chứa0; notebook hiện hành có hướng dẫn riêng | Khi đối chiếu nguồn residual head |
| [kaggle-ensemble.md](kaggle-ensemble.md) | Protocol ensemble lịch sử, pilot candidate-pools128 đã đo GPU; chưa có ensemble fullval | Khi đối chiếu thử nghiệm pool/fusion |
| [handoffs/2026-12-10-kaggle-vllm-handoff.md](handoffs/2026-12-10-kaggle-vllm-handoff.md) | Bàn giao mới nhất: fullval HF, vLLM chưa chạy GPU, RTX6000 bắt buộc offline; [prompt Codex](handoffs/CODEX_KAGGLE_VLLM_NEXT_SESSION_PROMPT.md) | Khi tiếp tục Kaggle/vLLM; ưu tiên hơn handoff cũ cùng ngày |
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
| [kaggle-full-val.md](kaggle-full-val.md) | Notebook BGE + Qwen Reranker trên toàn CIRR val, dùng lại runtime offline | Đổi protocol, Input hoặc kết quả fullval |
| [kaggle-vllm.md](kaggle-vllm.md) | Pilot vLLM local/HF cho Qwen reranker, log/VRAM worker, chưa promote | Đổi backend, env hoặc kết quả pilot |
| [three-week-execution-plan.md](three-week-execution-plan.md) | Phân công 5 người, kế hoạch thực nghiệm, kiểm chứng và các mốc nộp | Phân công hoặc mốc thực hiện thay đổi |
| [decisions/](decisions/) | Architecture Decision Record (ADR): mỗi quyết định quan trọng một file | Thêm, đổi hay thay kích thước model; diễn giải lại một luật |
| [research/](research/) | Rà soát tài liệu, paper, repo SOTA và đề xuất áp dụng (chưa phải quyết định) | Sau mỗi đợt research. Đề xuất được chọn thì chuyển thành ADR |
| [experiments/](experiments/) | Mỗi lần chạy thí nghiệm hoặc ablation một file, kèm bảng chỉ mục | Sau mỗi lần chạy có thể trích dẫn trong báo cáo |
| [submissions/log.md](submissions/log.md) | Mọi lần nộp Codabench: commit, config, điểm | Mỗi lần upload (số lần nộp có giới hạn) |
| [report/](report/) | Checklist báo cáo kỹ thuật, khai báo dataset ngoài và công cụ AI | Liên tục; hạn 31/12/2026 |
| [reference/](reference/) | Tài liệu gốc của môn (chỉ đọc) | Không bao giờ sửa |

Có thể dẫn mã yêu cầu (vd `CR-03`) trong commit, PR, ADR và báo cáo.
