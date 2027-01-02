# 0001. Bộ model hai tầng dưới ngân sách 4B

- **Trạng thái:** Đã chấp nhận cho nhánh BGE và DAG head, dùng để huấn luyện head và làm đối chứng.
- **Ngày:** 2026-11-18
- **Yêu cầu liên quan:** CR-01, CR-02, CR-03

## Bối cảnh

Nhóm cần một đối chứng hai tầng dùng mô hình mở, dưới 4 tỷ tham số, hỗ trợ truy vấn nhiều ảnh và có thể đo chi phí chấm lại. Xem [thiết kế hệ thống](../team-masterplan.md#4-kiến-trúc-và-ngân-sách-tham-số).

## Quyết định

- Tầng 1 dùng `BAAI/BGE-VL-large` (MIT), DAG-CIR head tự huấn luyện và index FAISS FlatIP.
- Tầng 2 dùng `Qwen/Qwen3-VL-Reranker-2B` (Apache-2.0). Gate dùng độ bất định của tầng 1 để quyết định khi nào chấm lại.
- Cấu hình có DAG head dùng **2.565.578.497 tham số**. Xem cách đếm và phép đo GPU trong [ADR 0003](0003-model-integration-and-training-fixes.md#kiểm-chứng-trên-gpu).

## Hệ quả

Script train DAG head mặc định dùng [cấu hình BGE](../../configs/default_4b_pipeline.yaml). CLI dựng index, truy hồi và demo mặc định dùng [Shared Qwen theo ADR 0008](0008-shared-qwen-retrieval-verifier.md). Hướng phát triển pipeline trên Kaggle hiện theo [ADR 0037](0037-wemm-v2d-v12d.md) và [ADR 0038](0038-second-round-v12d.md).
