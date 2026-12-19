# docs/

Tri thức dự án cho cả người và coding agent. Hướng dẫn cho agent nằm ở `../AGENTS.md`.

**Cấu hình hiện tại.** [Shared Qwen](../configs/shared_qwen_huy_phuc.yaml) dùng cho dựng index, truy hồi và demo. [BGE + DAG head](../configs/default_4b_pipeline.yaml) dùng cho nghiên cứu huấn luyện head. Các đối chứng cũ nằm trong [configs/](../configs/).

**Chọn đúng tập train.** Cả hai [manifest nghiên cứu](research/external-cir-import.md) có 31.116 truy vấn và đã thay 800 câu MERIT ngày 17/12. Bản `data/cirr_augmented_multi/` dùng nhãn phát hành với 27.017 ảnh gallery. Bản `data/cirr_distill/` thêm 7.669 cặp dương từ Qwen 32B và có 27.577 ảnh gallery. Các lượt Kaggle ngày 13–14/12 dùng bản cũ có 23.347 ảnh.

**PinPoint.** Áp dụng [ADR 0016](decisions/0016-pinpoint-evaluation.md) về suy luận, chấm điểm và kiểm tra trước khi nộp. Xem [kết quả chấm cục bộ](experiments/2026-12-15-pinpoint-holistic-head.md) và [nhật ký nộp Codabench](submissions/log.md) riêng.

| Đường dẫn | Mục đích | Cập nhật khi |
| :--- | :--- | :--- |
| [onboarding.md](onboarding.md) | Hướng dẫn đọc hiểu cho thành viên mới: lộ trình đọc, luồng xử lý một truy vấn, bản đồ code, trạng thái thật so với kế hoạch, việc cần làm, kiến thức cần học | Trạng thái dự án hoặc kiến trúc thay đổi đáng kể |
| [requirements.md](requirements.md) | Đặc tả yêu cầu từ PDF của môn, có mã (FR/DR/CR/EV/SR/RR), câu hỏi mở và ma trận truy vết | TA trả lời câu hỏi, hoặc môn học thông báo thay đổi |
| [team-masterplan.md](team-masterplan.md) | Kiến trúc `DAG-CIR-4B`, ngân sách tham số và ý tưởng đối chứng | Kiến trúc hoặc ngân sách tham số thay đổi |
| [three-week-execution-plan.md](three-week-execution-plan.md) | Phân công 5 người, kế hoạch thực nghiệm, kiểm chứng và các mốc nộp | Phân công hoặc mốc thực hiện thay đổi |
| [decisions/](decisions/) | Architecture Decision Record (ADR): mỗi quyết định quan trọng một file | Thêm, đổi hay thay kích thước model; diễn giải lại một luật |
| [research/](research/) | Rà soát tài liệu, paper, repo SOTA và đề xuất áp dụng (chưa phải quyết định) | Sau mỗi đợt research. Đề xuất được chọn thì chuyển thành ADR |
| [Sinh dữ liệu CIRR offline trên Kaggle](research/cir-labeling-kaggle.md) | Mining S1, rerank Qwen8B, chấm Source-ID 32B, kiểm artifact và tiếp tục theo checkpoint | Đổi cohort, artifact, định dạng nhãn hoặc cách tiếp tục |
| [Chạy Shared Qwen trên PinPoint bằng Kaggle](handoff/pinpoint-kaggle-runbook.md) | Lưu gallery và index PinPoint trên Kaggle, chạy RTX ngoại tuyến, chấm điểm tùy chọn | Đổi notebook, quy trình chấm điểm hoặc định dạng Private Test |
| [Dữ liệu CIR bổ sung](research/external-cir-import.md) | Nhập FashionIQ, M-FashionIQ và MERIT, ghép tập train với CIRR và tách gallery đánh giá | Thay đổi nguồn, cách chọn mẫu, manifest hoặc gallery |
| [Viết lại truy vấn MERIT](research/merit-query-paraphrases.md) | Đã ghép 800/1.891 câu, còn 1.091 câu. Xem riêng [pilot 200 câu](research/merit-paraphrase-pilot-200.md) | Chuẩn bị và kiểm tra câu trước khi ghép vào tập train |
| [experiments/](experiments/) | Mỗi lần chạy thí nghiệm hoặc ablation một file, kèm bảng chỉ mục | Sau mỗi lần chạy có thể trích dẫn trong báo cáo |
| [submissions/log.md](submissions/log.md) | Mọi lần nộp Codabench: commit, config, điểm | Mỗi lần upload (số lần nộp có giới hạn) |
| [report/](report/) | Checklist báo cáo kỹ thuật, khai báo dataset ngoài và công cụ AI | Liên tục; hạn 31/12/2026 |
| [reference/](reference/) | Tài liệu gốc của môn (chỉ đọc) | Không bao giờ sửa |

Có thể dẫn mã yêu cầu (vd `CR-03`) trong commit, PR, ADR và báo cáo.
