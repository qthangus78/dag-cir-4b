# ADR0013 — Bộ so sánh retrieval local dưới 4B

- Ngày: 10/12/2026.
- Trạng thái: chấp nhận triển khai thí nghiệm; chưa thay production.

Tạo `pipeline_lab/` độc lập theo yêu cầu người dùng để so các backbone mới. Chỉ CIRR val, cùng query selection và toàn gallery; không dùng PinPoint hoặc audit teacher train để chọn model.

BGE native composition đối chứng với Clipstral/SigLIP2 ghép vector ảnh–text normalize, chưa train head. Ensemble BGE+Clipstral hợp Top50 bằng RRF trước cùng reranker Qwen2B. Tất cả full pool50, cùng fusion cố định; khác production có gate/clone penalty. Ngân sách tính cả model indexing đã unload. Đếm thực khi load, pin revision cả code/weights, không fallback.

Ngân sách chưa head: BGE+Qwen2B **2.555.148.545**; Clipstral+Qwen2B **3.369.152.257**; SigLIP2+Qwen2B **3.264.087.730**; ensemble **3.796.768.770**. Clipstral và SigLIP2 dùng Apache2.0 theo [model card Mistral](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) và [model card SigLIP2](https://huggingface.co/google/siglip2-so400m-patch16-512). Qwen Embedding2B+reranker2B vượt4B nên không triển khai tổ hợp này. PE-Core và Qwen retrieval-only để sau.

Chạy process tuần tự để vừa8GB. Chi phí index/retrieval/rerank tách riêng. Chọn mAP@10 trước run; pilot128query không chứng minh thắng trên PinPoint. Chưa tối ưu latency ensemble end-to-end hoặc train head mới. Chỉ đổi pipeline chính sau phép so đầy đủ và ADR tiếp theo.
