---
paths:
  - "src/models/**/*.py"
  - "src/pipeline/**/*.py"
  - "configs/**/*.yaml"
  - "requirements.txt"
---

# Luật cho model và ngân sách tham số

- Tổng tham số của mọi mô hình neural trong pipeline cuối phải ≤ 4.000.000.000 (CR-03). Tính cả mô hình chỉ chạy offline (ví dụ encode corpus) cho tới khi TA trả lời câu hỏi §11 Q5 trong requirements.
- Mọi model phải đi qua `PipelineComplianceAuditor.register_component` kèm license. Không thêm license vào `APPROVED_OPEN_LICENSES` khi chưa kiểm tra model card.
- Chỉ dùng model open-weight từ hub công khai (vd Hugging Face) với license mở (CR-01). Không dùng client API độc quyền (CR-02).
- Khi đổi `expected_*params`, `model_name` hoặc `backbone_name` trong config: cập nhật bảng ngân sách ở `docs/team-masterplan.md` §4 và viết ADR trong `docs/decisions/`.
- Thành phần model mới có thể rơi về bản dự phòng thì phải:
  - có cờ cho biết đang dùng bản dự phòng (như `is_fallback`, `using_fallback`, `has_trained_weights`);
  - được liệt kê trong `AutonomousCIRPipeline._detect_fallbacks`.

  Chế độ nghiêm ngặt (`allow_local_fallback=False`) phải ném `FallbackModelError`.
- Không xóa đường fallback, vì test chạy không có `torch`. Script sinh submission phải giữ mặc định nghiêm ngặt.
