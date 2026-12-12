# 0005. Mining ứng viên CIRR train bằng BGE-VL-MLLM-S1

- **Trạng thái** Đã chọn cho đợt mining offline.
- **Ngày** 2026-12-10.
- **Yêu cầu liên quan** DR-02, CR-01, CR-02, CR-03 và Q5.

## Bối cảnh

Nhóm cần chọn tám ứng viên để chuẩn bị pseudo-label cho cùng 1.200 query CIRR train đã khóa. BGE-VL-MLLM-S1 mã hóa chung ảnh tham chiếu và câu modification. S1 có khoảng 7,57B tham số và tự nó vượt trần 4B của hệ thống dự thi. [Model card BGE](https://huggingface.co/BAAI/BGE-VL-MLLM-S1) · [Quy mô mô hình](https://bge-model.com/bge/bge_vl.html) · [Ràng buộc hệ thống](../requirements.md#4-ràng-buộc-hệ-thống-constraint-requirements)

## Quyết định

Hai notebook chạy offline trên CIRR train để tạo ứng viên rà ảnh. S1 dùng ảnh 512 × 512, xuất index FAISS FlatIP và top 20 sau khi loại ảnh tham chiếu. Lượt chấm dùng Qwen3-VL-Reranker-8B (Apache-2.0) cho toàn bộ pool S1 v4. Mỗi cặp gồm ảnh tham chiếu, câu modification gốc và ảnh ứng viên. Giữ sáu ảnh đầu theo Qwen, rồi lấy hai ảnh còn lại có thứ hạng S1 cao nhất trong top 10 gốc. Nếu anchor chính thức tự xuất hiện trong thứ hạng, giữ ảnh và đánh dấu `is_official_anchor`. [Model card Qwen](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B)

## Hệ quả

Manifest lưu số tham số thực đếm, kết quả audit riêng của từng model và cờ `valid_for_submission: false`, `train_eligible: false`. Cả S1 và Qwen8B đều vượt trần tham số. Artifact dành cho rà ảnh. Việc dùng dữ liệu phát sinh để train vẫn phụ thuộc vào duyệt nhãn và kết luận Q5. [Câu hỏi mở](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)
