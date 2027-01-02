# Tài liệu dự án

**Pipeline phát triển chính trên Kaggle** dùng WeMM Query V2-D + Reranker LoRA V12-D, một lượt truy hồi với 80 ứng viên. Tổng cộng 3.987.925.824 tham số khi suy luận, gồm cả mô hình dựng chỉ mục. Nguồn câu, nhãn train do AI hỗ trợ vẫn chờ TA xác nhận trước khi nộp. [ADR chọn cặp](decisions/0037-wemm-v2d-v12d.md) · [ADR chọn số ứng viên](decisions/0038-second-round-v12d.md)

**CLI và web demo** mặc định dùng Shared Qwen. Nhánh Shared Qwen có tùy chọn dùng LoRA V10. Nhánh BGE phục vụ huấn luyện DAG head và đối chứng. [Shared Qwen](../configs/shared_qwen_huy_phuc.yaml) · [Shared Qwen + LoRA V10](../configs/shared_qwen_lora_v10.yaml) · [BGE + DAG head](../configs/default_4b_pipeline.yaml)

| Đọc khi cần | Tài liệu |
| :--- | :--- |
| Bắt đầu với repo, tìm entry point và chạy thử | [Onboarding](onboarding.md) · [README của repo](../README.md) · [Hướng dẫn agent](../AGENTS.md) |
| Tra yêu cầu, mốc nộp và quy cách từng phase | [Đặc tả yêu cầu](requirements.md) · [Đề gốc của môn](reference/CS419-Project-Description.pdf) |
| Đọc thiết kế, ngân sách tham số và lịch phân công ban đầu | [Thiết kế hệ thống](team-masterplan.md) · [Kế hoạch ba tuần](three-week-execution-plan.md) |
| Tra một quyết định hoặc số đo | [ADR](decisions/README.md) · [Nhật ký thí nghiệm](experiments/README.md) |
| Chọn hoặc tái lập dữ liệu train | [Các phiên bản tập ghép](research/external-cir-import.md) · [Gán nhãn CIRR trên Kaggle](research/cir-labeling-kaggle.md) · [Viết lại MERIT](research/external-cir-import.md#viết-lại-truy-vấn-merit) · [Dữ liệu train embedder](decisions/0025-embed-train-data.md) |
| Tra thiết kế reranker | [V7](experiments/2026-12-19-reranker-lora-v7.md#thiết-kế-v7) · [V8](experiments/2026-12-21-reranker-lora-v8.md#lịch-v8) · [V9 và V9-B](research/2026-12-22-reranker-lora-v9.md) |
| Đọc nghiên cứu về WeMM | [Đối chứng Qwen](research/2026-12-25-wemm-embedding-trial.md) · [LoRA truy vấn](research/2026-12-28-wemm-embed-lora.md) · [Khả năng khái quát](research/2026-12-28-lora-generalization.md) · [Xếp hạng V2-D + V12-D](research/2026-12-29-wemm-qwen-ranking.md) |
| Tra công trình liên quan | [Tổng quan tháng 11](research/2026-11-25-sota-review.md) |
| Chạy PinPoint, kiểm tra ZIP và đối chiếu lượt nộp | [Shared Qwen trên Kaggle](../README.md#pinpoint-on-rtx-pro-6000) · [Quy tắc chấm cục bộ](decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint) · [Truy vết cấu hình](decisions/0018-yaml-submission-trace.md) · [Nhật ký Codabench](submissions/log.md) |
| Viết báo cáo và khai báo dữ liệu, công cụ AI | [Checklist báo cáo](report/README.md) |
