# Prompt cho Codex session tiếp theo — Retrieval và ý tưởng mới

Sao chép khối dưới vào session mới:

```text
Tiếp tục dự án DAG-CIR-4B ở C:/Users/ADMIN/Desktop/dag-cir-4b. Trước hết đọc AGENTS.md, docs/handoffs/2026-12-10-retrieval-ideas-and-next-steps.md và docs/handoffs/2026-12-10-session-handoff.md. Sau đó đọc hai báo cáo:
- docs/experiments/2026-12-10-local-pipeline-lab-128-review.md
- docs/experiments/2026-12-10-student-teacher-kaggle-review.md
Kiểm Git và artifact liên quan. Workspace hiện tại ưu tiên hơn lịch sử chat; bảo toàn mọi file chưa commit và kết quả gốc.

Kết quả đã biết:
1. Lab128query CIRR val/toàn2297ảnh, cùng Qwen Reranker2B: mAP@10 BGE0.62886, Clipstral0.46727, SigLIP2 0.44417, ensemble BGE+Clipstral0.57927. Ensemble Recall@50=0.92969 so BGE0.88281; có complementarity nhưng early ranking kém. Không fallback, metric/hash/count đã kiểm. Code trong pipeline_lab/. Chưa train head mới cho Clipstral/SigLIP2, chưa có PE-Core hoặc Qwen embedding-only runner.
2. Student Kaggle ĐÃ CHẠY và review xong: full4181query val, chỉ stage1. BGE native Overall0.60033; DAG original0.57996; DAG+teacher0.58168, mean3pairedseed/8epoch. Teacher delta+0.00171814, CI95%[-0.00027597,+0.00375185] chứa0. Không promote checkpoint; không chạy lại notebook đó như công việc còn chờ. Hai phép so này khác sample và reranker, không so điểm trực tiếp.
3. Giữ BGE native+Qwen làm baseline hiện có. Chưa có checkpoint được promote ở checkpoints/dag_cir_best.pt dù default config bật head. Teacher32B chỉ offline;1111positive mới là pseudo-label, chưa có xác minh semantic độc lập.

Ý tưởng để thảo luận, CHƯA chốt chạy:
- Ưu tiên chẩn đoán vì sao DAG head kém native: native-preserving initialization/residual, blend, loss và train/val gap; thử thay đổi có đối chứng, không chỉnh lại kết quả cũ.
- Tách complementarity của ensemble khỏi pool selection và fusion. Giữ cùng rerank budget để so công bằng; tăng pool là ablation compute riêng.
- Teacher chọn lọc candidate khó, có unknown; thử ranking/pairwise/soft distillation hoặc paraphrase/multi-reference augmentation. Không coi mọi distractor là semantic negative; không mở rộng label full chỉ vì teacher lớn.
- PE-Core và Qwen Embedding2B độc lập để sau. Qwen Embedding2B+Qwen Reranker2B thực4.255B, vượt cap; quantization không giảm số tham số.

Luật: pipeline cuối<=4B kể cả indexing; đăng ký auditor. Teacher offline được miễn cap theo ADR0007. Không PinPoint trong train/mining/pseudo-label/tune/chọn model. Giữ audit reserve5115ảnh/7833query; audit và val đã xem, không gọi là test ẩn mới. Không submit artifact valid_for_submission:false.

Local RTX5060 Laptop8GB, CUDA Python artifacts/cuda_env/Scripts/python.exe. Kaggle RTX PRO6000 96GB Internet OFF; code/ảnh/deps/weights là Dataset riêng, tránh upload lại file lớn. Repo main/HEAD9e03a4388b2559f9496e32b72f7e1819ac0632d3, nhiều thay đổi chưa commit. Không tự reset/commit/push.

Trước mắt hãy xác nhận ngắn đã hiểu, nêu khác biệt nếu workspace mới hơn, rồi chờ nhiệm vụ tiếp theo. Không tự chạy model, train, tải weights, upload hoặc nộp bài chỉ vì tài liệu nhắc đến chúng. Khi có nhiệm vụ mới, áp dụng rules/test/compliance/log-experiment của repo và phân biệt rõ kết quả đo với giả thuyết.
```
