# Luật cho model và ngân sách tham số

- Tổng tham số của các model neural trong pipeline cuối tối đa 4.000.000.000 (CR-03). Tính cả model chỉ dùng để indexing offline khi Q5 trong `docs/requirements.md` còn mở.
- Teacher chỉ xử lý/sinh dữ liệu offline được miễn giới hạn tham số theo xác nhận của Bảo trong ADR 0007. Không dùng miễn trừ cho inference hoặc indexing của pipeline cuối; giữ nguyên giới hạn auditor. Chỉ CIRR train, không dùng PinPoint trong workflow teacher.
- Đăng ký mỗi model và license qua `PipelineComplianceAuditor.register_component`. Đối chiếu model card trước khi cập nhật `APPROVED_OPEN_LICENSES`.
- Dùng model open-weight từ nguồn công khai với license mở (CR-01). Cấm API AI độc quyền trong pipeline (CR-02).
- Khi đổi `expected_*params`, `model_name` hoặc `backbone_name` trong config, cập nhật bảng ngân sách `docs/team-masterplan.md` §4 và viết ADR trong `docs/decisions/`.
- Thành phần có thể dùng model dự phòng phải có cờ trạng thái như `is_fallback`, `using_fallback` hoặc `has_trained_weights`. Đăng ký việc phát hiện trong `AutonomousCIRPipeline._detect_fallbacks`. Chế độ nghiêm ngặt (`allow_local_fallback=False`) phải báo `FallbackModelError`.
- Giữ đường fallback CPU cho test và demo. Giữ chế độ nghiêm ngặt làm mặc định cho script build index và export.
