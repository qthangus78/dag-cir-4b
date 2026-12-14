---
name: handoff-session
description: Lưu trạng thái project và tạo prompt cho Codex tiếp tục trong session mới. Dùng khi người dùng muốn đổi session, lưu ngữ cảnh hoặc xin prompt bàn giao.
---

# Bàn giao session Codex

Chỉ tạo tài liệu và prompt khi người dùng yêu cầu bàn giao; tuân thủ `AGENTS.md` và chỉ dẫn mới nhất.

## Cách làm

1. Đọc yêu cầu hiện tại, `AGENTS.md` và các file/config/log liên quan. Ưu tiên workspace thực tế hơn bàn giao cũ.
2. Dùng lệnh đọc ngắn kiểm repo, nhánh, HEAD, upstream và thay đổi staged/unstaged/untracked; ghi thời điểm snapshot. Chỉ xác nhận đã push khi có bằng chứng.
3. Tạo `docs/handoffs/YYYY-MM-DD-HHmm-session-handoff.md`, ghi timezone; thêm suffix nếu trùng tên. Nội dung gồm:
   - Mục tiêu, điểm dừng, việc đã làm và bước tiếp theo.
   - Snapshot Git, thay đổi chưa commit và công việc đang sửa cùng repo.
   - Entry point/config hiện hành, quyết định quan trọng và file lịch sử dễ chọn nhầm.
   - Kết quả có nguồn log/run ID/báo cáo; phân biệt test CPU/mock, GPU thật, partial/lỗi và submission.
   - Artifact/input/output cần giữ, nhất là file chỉ có local; việc/lệnh đang chờ người dùng.
   - Ràng buộc và phạm vi ủy quyền cần mang sang; với Kaggle giữ RTX6000 Internet OFF, T4x2 có thể ON.
4. Đặt prompt sao chép ở cuối file trong code block `text`. Prompt chứa đường dẫn repo/bàn giao, yêu cầu đọc AGENTS, nhánh/HEAD, điểm dừng và nhiệm vụ tiếp theo. Nhắc kiểm workspace mới hơn và bảo toàn code/artifact.
5. Cập nhật link trong `docs/handoffs/LATEST.md`, giữ lịch sử và ghi chú khác. Kiểm link rồi trả đường dẫn cùng prompt ngay trong câu trả lời.

Nếu chỉ xin lưu ngữ cảnh, prompt yêu cầu session mới xác nhận rồi chờ; nếu đã giao việc tiếp theo, ghi đúng việc và quyền thực hiện. Ghi “chưa xác minh” cho thông tin thiếu bằng chứng; không suy test/GPU/job còn chạy từ lịch sử.

Không tự chạy test/model, rehash file lớn, đóng gói, commit/push hoặc mở session chỉ để bàn giao. Giữ file gốc, không chép secrets; đừng báo workspace sạch khi chính tài liệu mới còn chưa commit.
