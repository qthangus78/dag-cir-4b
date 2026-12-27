# Tài liệu dự án

**Pipeline mặc định** dùng [Shared Qwen](../configs/shared_qwen_huy_phuc.yaml) để dựng index, truy hồi và chạy web demo. **Cấu hình cuối để nộp** là [Shared Qwen + LoRA V10](../configs/shared_qwen_lora_v10.yaml), theo [ADR 0024](decisions/0024-choose-lora-v10.md). Nhánh [BGE + DAG head](../configs/default_4b_pipeline.yaml) phục vụ huấn luyện head và đối chứng.

| Đọc khi cần | Tài liệu |
| :--- | :--- |
| Bắt đầu với repo, tìm entry point và chạy thử | [Onboarding](onboarding.md) · [README của repo](../README.md) · [Hướng dẫn agent](../AGENTS.md) |
| Tra yêu cầu, mốc nộp và quy cách từng phase | [Đặc tả yêu cầu](requirements.md) · [Đề gốc của môn](reference/CS419-Project-Description.pdf) |
| Đọc thiết kế, ngân sách tham số và lịch phân công ban đầu | [Thiết kế hệ thống](team-masterplan.md) · [Kế hoạch ba tuần](three-week-execution-plan.md) |
| Tra một quyết định hoặc số đo | [ADR](decisions/README.md) · [Nhật ký thí nghiệm](experiments/README.md) |
| Chọn hoặc tái lập dữ liệu train | [Các phiên bản tập ghép](research/external-cir-import.md) · [Gán nhãn CIRR trên Kaggle](research/cir-labeling-kaggle.md) · [Viết lại MERIT](research/merit-query-paraphrases.md) · [Dữ liệu train embedder](decisions/0025-embed-train-data.md) |
| Đọc kế hoạch nghiên cứu trước khi chạy | [Thử embedder WeMM](research/2026-12-25-wemm-embedding-trial.md) · [LoRA V7](research/2026-12-19-reranker-lora-v7.md) · [Rà soát SOTA tháng 11](research/2026-11-25-sota-review.md) |
| Chạy PinPoint, kiểm tra ZIP và đối chiếu lượt nộp | [Runbook Kaggle](handoff/pinpoint-kaggle-runbook.md) · [Quy tắc chấm cục bộ](decisions/0016-pinpoint-evaluation.md) · [Truy vết cấu hình](decisions/0018-yaml-submission-trace.md) · [Nhật ký Codabench](submissions/log.md) |
| Viết báo cáo và khai báo dữ liệu, công cụ AI | [Checklist báo cáo](report/README.md) |
