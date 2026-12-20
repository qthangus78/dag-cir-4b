# ADR 0008 — Dùng chung trọng số giữa truy hồi Qwen và verifier

- **Ngày** 2026-12-12
- **Trạng thái** Đã chấp nhận làm mặc định cho truy hồi và demo từ 14/12/2026. [Benchmark CIRR val](../experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md)

## Bối cảnh

Nhánh Huy tại `b4cc6de` dùng Qwen3-VL-Embedding-2B để truy hồi theo cosine. Nhánh Phúc tại `3d7bf1d` dùng Qwen3-VL-Reranker-2B để chấm tổng thể hoặc từng điều kiện. Hai checkpoint độc lập có tổng 4.255.064.064 tham số, vượt CR-03.

## Quyết định

- Dùng checkpoint [Embedding](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) và [Reranker](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B/tree/4bd860ac4f15ad1897a214615cccc700f8f71818) với revision đầy đủ và giấy phép Apache-2.0. Đã đối chiếu SHA-256 mọi khối byte trong 315 tensor `model.visual` và trong `model.language_model.embed_tokens.weight` của hai checkpoint.
- Trong một tiến trình, nối hai nhánh tới cùng module ảnh và embedding token. Đầu ra yes/no của reranker dùng trọng số buộc chung với embedding token. Kiểm tra giá trị và danh tính đối tượng trước khi audit và suy luận.
- Đếm bằng PyTorch trên bốn tập tham số rời nhau. Ghi revision và giấy phép theo vai trò. Build index offline chỉ cần model tầng một. Tầng một dùng cùng encoder nêu trong audit khi truy hồi.
- Giữ đầu vào ảnh + câu gốc và tìm kiếm cosine của Huy. Với nhiều ảnh, đưa các ảnh theo thứ tự vào cùng một truy vấn. Tầng hai dùng rule xác định điều kiện theo số/thứ tự ảnh xuất hiện rõ ràng trong văn bản và dùng phép gộp của Phúc. Trường hợp mơ hồ hoặc một ảnh dùng verifier tổng thể. Toàn bộ thao tác xếp hạng chỉ đọc đầu vào truy vấn và kho ảnh.

| Thành phần | Tham số |
| --- | ---: |
| Bộ mã hóa ảnh dùng chung | 406.957.056 |
| Embedding token dùng chung, gồm trọng số buộc chung của đầu ra yes/no | 311.164.928 |
| Decoder riêng của tầng truy hồi | 1.409.410.048 |
| Decoder riêng của verifier | 1.409.410.048 |
| **Tổng tham số duy nhất** | **3.536.942.080** |

## Hệ quả

- Dùng `--phase all` để audit và giữ danh tính module dùng chung trong lúc xếp hạng. Cấu hình trộn điểm và thứ tự suy luận được khóa qua fingerprint. Mỗi mô hình được nạp ở cùng dtype và thiết bị.
- Tạo index với pipeline đã ghép để ghi nhận revision và cấu hình xử lý ảnh. Khi hai nhánh chia sẻ đúng trọng số và cách tạo vector gallery giữ nguyên, có thể tái dùng index tương thích. Index FAISS rời trên nhánh Huy có 2.297 vector 2.048 chiều và khớp ID CIRR `val` sau khi bỏ tiền tố `cirr:img:`. Cần xác minh cách tạo vector và đối chiếu embedding trước khi chuyển sang định dạng index của pipeline.
- Kiểm tra embeddings, điểm verifier và thứ hạng so với hai bộ trọng số nạp độc lập trước khi chọn phương pháp báo cáo. Mọi kiểm chứng hoặc chọn cấu hình dùng dữ liệu CIRR và bộ dev hợp lệ. Các bản xuất fallback vẫn mang cờ không nộp.

### Phạm vi mặc định

Pipeline, CLI dựng index và truy hồi, demo CPU và web dùng `configs/shared_qwen_huy_phuc.yaml` khi không chỉ định cấu hình. CLI dựng index và truy hồi bật chế độ nghiêm ngặt. Khi chạy truy hồi BGE theo từng pha, truyền cấu hình BGE cụ thể. Script train DAG head mặc định dùng `configs/default_4b_pipeline.yaml` vì head được train với đặc trưng của BGE.
