# Prompt cho Codex session mới

```text
Tiếp tục dự án DAG-CIR-4B ở C:/Users/ADMIN/Desktop/dag-cir-4b.
Đọc AGENTS.md, docs/handoffs/2026-12-10-kaggle-vllm-handoff.md và docs/kaggle-vllm.md. Kiểm git status, HEAD và các file liên quan; workspace/artifact thật ưu tiên hơn lịch sử. Giữ mọi thay đổi chưa commit, ZIP gốc và checkpoint; không tự reset/clean/commit/push.

Trạng thái quan trọng:
- Baseline đã chạy thành công full CIRR val: BGE-VL-large native → exact cosine Top50 → Qwen3-VL-Reranker-2B HF → fusion0.32/0.68; tổng2.555B, không DAG/gate trong run này. 4181query/2297gallery, mAP@10=0.64888, Overall=0.68631, 27.642pairs/s, peakallocated49.609GiB. ZIP kaggle_results/bge_qwen_full_val_20261210_115209_results.zip, báo cáo docs/experiments/2026-12-10-bge-qwen-full-val-v2-kaggle-review.md.
- Student/DAG đã train và review, cả original/teacher đều dưới BGE native; chưa promote checkpoint. Teacher Qwen3-VL-32B BF16 chỉ offline. Không chạy lại student hoặc mở full labeling như việc còn chờ.
- Adapter vLLM Qwen reranker + notebookpilot32query đã có code,128unit test PASS với mocks và compliance PASS, nhưng CHƯA chạy vLLM GPU thật; chưa có bằng chứng tăng tốc/parity.
- RTX PRO6000 96GB của tài khoản này BẮT BUỘC Internet OFF; T4 x2 có thể Internet ON. Bootstrap vLLM hiện vẫn pip online, nên notebook vLLM CHƯA sẵn sàng chạy RTX6000. Cần wheelhouse offline đầy đủ và cài strict offline, preflight actual CUDA forward, rồi pilot HF/vLLM cùng inputs. ZIP vLLM v1 là bundle cũ, chưa có sửa Internet/offline; đừng gửi như đã sẵn sàng.
- Mọi notebook phải có log live xuyên subprocess: calibration tried/selected, batch/OOM, gallery/query/pairs processed/total, speed/ETA/VRAM và log file. Tối ưu throughput thực đo, không ép lấp96GB. Giữ weights/data riêng để tránh upload lại.
- Cho phép local vLLM và SDK dependencies, cấm gọi API AI độc quyền/cloud fallback. Pipeline cuối<=4B, không dùng PinPoint để train/tune/pseudo-label/chọn model; giữ auditor/guards và không submit valid_for_submission:false.

Branch hiện tại LeBao, HEAD khi bàn giao4b7855c0fa20922fc84b44355ee838d0dceabac7, nhiều file modified/untracked. Handoff cũ cùng ngày có branch/HEAD cũ; đọc bản kaggle-vllm mới trước. Tài liệu nêu việc tiếp theo là gợi ý, không tự cho phép chạy model, tải dependencies/weights lớn, upload hay nộp bài.

Trước mắt xác nhận ngắn đã hiểu trạng thái, nêu khác biệt nếu workspace mới hơn, rồi chờ nhiệm vụ tiếp theo. Khi được giao triển khai, đọc rules tương ứng, kiểm thử thích hợp, compliance-auditor theo AGENTS và log-experiment cho kết quả chạy thực.
```
