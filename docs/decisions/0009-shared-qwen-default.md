# 0009. Dùng Shared Qwen làm mặc định cho truy hồi và demo

- Đã chấp nhận ngày 14/12/2026.
- Yêu cầu liên quan gồm CR-03, CR-06 và RR-10.

## Bối cảnh

[Benchmark trên 4.181 truy vấn CIRR val](../experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md) đạt mAP@10 64,79% và Recall@10 89,40% sau trộn điểm. [ADR 0008](0008-shared-qwen-retrieval-verifier.md) xác nhận hai tầng dùng tổng cộng 3.536.942.080 tham số khi chia sẻ trọng số.

## Quyết định

Pipeline, CLI dựng index và truy hồi, demo CPU và web dùng `configs/shared_qwen_huy_phuc.yaml` khi không chỉ định cấu hình. Giữ nguyên hai checkpoint, cách audit và thiết lập suy luận. Luồng build index và truy hồi vẫn mặc định nghiêm ngặt.

## Hệ quả

Truy hồi Shared Qwen chạy với `--phase all` để kiểm tra hai tầng dùng chung module trong một tiến trình. Dựng index chỉ nạp tầng truy hồi. Cần dùng index Shared Qwen tương thích. Các lệnh tách pha BGE phải truyền cấu hình BGE cụ thể. Script train DAG head giữ `configs/default_4b_pipeline.yaml` vì dùng đặc trưng riêng của BGE.
