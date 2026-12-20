# Tài liệu dự án

**Pipeline mặc định** dùng [Shared Qwen](../configs/shared_qwen_huy_phuc.yaml) để dựng index, truy hồi và chạy web demo. Nhánh [BGE + DAG head](../configs/default_4b_pipeline.yaml) phục vụ huấn luyện head và đối chứng.

| Đọc khi cần | Tài liệu |
| :--- | :--- |
| Bắt đầu với repo, tìm entry point và chạy thử | [Onboarding](onboarding.md) · [README của repo](../README.md) · [Hướng dẫn agent](../AGENTS.md) |
| Tra yêu cầu, mốc nộp và quy cách từng phase | [Đặc tả yêu cầu](requirements.md) · [Đề gốc của môn](reference/CS419-Project-Description.pdf) |
| Đọc thiết kế, ngân sách tham số và lịch phân công ban đầu | [Thiết kế hệ thống](team-masterplan.md) · [Kế hoạch ba tuần](three-week-execution-plan.md) |
| Tra một quyết định hoặc số đo | [ADR](decisions/README.md) · [Nhật ký thí nghiệm](experiments/README.md) |
| Chọn hoặc tái lập dữ liệu train | [Các phiên bản tập ghép](research/external-cir-import.md) · [Gán nhãn CIRR trên Kaggle](research/cir-labeling-kaggle.md) · [Viết lại MERIT](research/merit-query-paraphrases.md) |
| Đọc kế hoạch nghiên cứu trước khi chạy | [LoRA V5](research/2026-12-17-kaggle-reranker-lora.md) · [V6](research/2026-12-18-reranker-lora-v6.md) · [V7](research/2026-12-19-reranker-lora-v7.md) · [Attention hai chiều cho embedding](research/2026-12-17-qwen-bidirectional-lora.md) · [Rà soát SOTA tháng 11](research/2026-11-25-sota-review.md) |
| Chạy PinPoint, kiểm tra ZIP và đối chiếu lượt nộp | [Runbook Kaggle](handoff/pinpoint-kaggle-runbook.md) · [Quy tắc chấm cục bộ](decisions/0016-pinpoint-evaluation.md) · [Truy vết cấu hình](decisions/0018-yaml-submission-trace.md) · [Nhật ký Codabench](submissions/log.md) |
| Viết báo cáo và khai báo dữ liệu, công cụ AI | [Checklist báo cáo](report/README.md) |
