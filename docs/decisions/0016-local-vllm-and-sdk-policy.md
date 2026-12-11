# ADR0016 — Cho phép vLLM local, cấm gọi API AI độc quyền

- Ngày:10/12/2026.
- Trạng thái: chấp nhận theo yêu cầu trực tiếp của người dùng.

## Quyết định

Cho phép vLLM local với mô hình open-source/open-weight, giữ cap4B của pipeline cuối. SDKopenai/anthropic hoặc tương tự được phép cài/import như dependency hoặc protocolclient cho localserver. Có SDK không tự nó là gọi dịch vụ AI độc quyền; bỏ suy luận quá chặt từ sys.modules trước đây.

CR-02 vẫn cấm gọi API AI độc quyền, gửi ảnh/query tới dịch vụ đó hoặc cloudfallback. Không miễn trừ mới cho parameters, weights/license, trainPinPoint hoặc submission. Tải model/package công khai không phải inferenceAPI.

vLLM in-process không cần HTTPendpoint. Client HTTP/SDK phải validate và đăng ký endpoint loopback bằng `PipelineComplianceAuditor.register_local_inference_endpoint` trước khởi tạo/call. Không credentials cloud, redirect ngoài loopback, proxy/fallback ra ngoài hoặc localproxy chuyển tiếp sang AIservice. Dùng transport không theo redirect/không thừa hưởng proxy ngoài; endpoint đổi thì validate lại trước request. Kiểm model thực chạy local, không chỉ tênURL.

## Auditor và giới hạn

`verify_no_proprietary_apis` không chặn chỉ vì importSDK. Nó kiểm endpoint đã đăng ký; report ghi SDK hiện diện dưới dạng thông tin. Đích HTTP(S) chỉ loopbackliteral hoặc localhost, không userinfo/query/fragment/port0; cloud/spoofedhost/portmalformed bị chặn. Lỗi không inURL có thể chứasecret.

Đây là kiểm cấu hình, **không phải network sandbox**, không chứng minh không có request ngoài đường đã đăng ký. Review phải kiểm callsite/transport/redirect/proxy, không coi reportcompliant là audit toànmạng. Không monkeypatchSDK hoặc tắt auditor.

## Phạm vi lượt này

Chỉ đổi policy, auditor và test. Chưa cài vLLM hoặc thay backend/notebook/result đã đo. Dependencycompatibility/ABI/CUDA, preprocessing, score/ranking và hiệu năng phải đo riêng trướcfullrun. Không gọi đây là xác nhận mới của giảng viên; yêu cầu môn cấmAPIđộcquyền giữ nguyên.
