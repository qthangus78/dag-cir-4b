# 0001. Bộ model hai tầng dưới ngân sách 4B

- **Trạng thái:** Đã chấp nhận cho nhánh BGE và DAG head. [ADR 0008](0008-shared-qwen-retrieval-verifier.md) ghi cấu hình mặc định hiện nay cho truy hồi và demo.
- **Ngày:** 2026-11-18
- **Yêu cầu liên quan:** CR-01, CR-02, CR-03
- **Cập nhật số đo:** [ADR 0003](0003-model-integration-and-training-fixes.md#quyết-định) ghi `exact_pytorch` là **2.565.578.497** tham số cho cấu hình có DAG head.

## Bối cảnh

Pipeline cuối được dùng tối đa 4B tham số neural (CR-03), và chỉ dùng model open-weight (CR-01, CR-02). Các baseline mạnh nhất trên PinPoint hoặc vượt 4B, hoặc dùng API độc quyền. PinPoint nhấn vào truy vấn nhiều ảnh, câu diễn đạt lại hoặc câu hỏi, và hard negative tường minh (`requirements.md` §1). Chi tiết: `team-masterplan.md` §3–4.

## Quyết định

- Tầng 1: `BAAI/bge-vl-large` (MIT, khai báo 0.428B) + DAG-CIR head tự train (~0.010B), dùng index FAISS FlatIP.
- Tầng 2: `Qwen/Qwen3-VL-Reranker-2B` (Apache-2.0, khai báo 2.128B), bật/tắt theo độ bất định của tầng 1.
- Tổng khai báo: 2.566.429.952 tham số. Cấu hình ở `configs/default_4b_pipeline.yaml`.

## Hệ quả

- Còn dư khoảng 1.43B cho một nhánh tầng 1 thứ hai (masterplan nhắc tới SigLIP2, 0.88B).
- Các con số trên là **số khai báo**. Audit trong `outputs/demo_verification/diagnostics.json` chạy ở chế độ fallback (`counted_mode: declared_architecture`). Trước khi viết báo cáo, cần chạy lại với weights thật và ghi số `exact_pytorch` vào đây.
