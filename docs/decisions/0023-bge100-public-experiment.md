# ADR0023 — Notebook riêng BGE100+Qwen cho public experiment T4x2

- Ngày: 2026-12-11
- Trạng thái: Đã chuẩn bị notebook/code; chờ người dùng chạy test và GPU.

## Bối cảnh

BGE100+Qwen đã được đo fullval RTX BF16; người dùng muốn chạy phương pháp này trên
public test T4x2. Workflow ADR0022 hiện hỗ trợ nhiều arm và đã có đường experiment,
nhưng generator/hướng dẫn cần chọn riêng BGE100 và phân biệt rõ với chuẩn bị nộp bài.

## Quyết định

Thêm profile `bge100`: chỉ BGE Top100+Qwen HF FP16, alpha0,68, output50, không train,
không xuất thêm native/BGE50/ensemble. Tổng2.555.148.545param giữ nguyên ADR0022.
Chạy toàn4181query/2297ảnh từ public CSV chính thức, ảnh lấy CIRR Input có manifest.
Hai GPU chia query rời,418.100cặp; không hứa parity với BF16 RTX hoặc điểm Codabench.

Mặc định experiment giữ snapshot/Git dirty/hash, được chạy dù source chưa commit,
valid_for_submission:false, không tạo ZIP nộp. Đây không phải nới quy tắc submission:
mode submission vẫn bắt buộc clean commit và preflight/nhóm trưởng upload. Notebook
submission có suffix riêng, không ghi đè file experiment. Không chuyển cờ output
experiment cũ để nộp. Public labels chỉ dùng metric sau khi ranking/export cố định.

## Hệ quả

Người dùng chỉ cần import notebook BGE100, T4x2 InternetON, Add Input CIRR đã upload;
code/CSV nhúng, weights/packages tải Internet. Không commit/download/model/test do agent
tự chạy; agent chỉ tạo file nguồn và kiểm nhanh cú pháp. Test/GPU do người dùng chạy.
Các notebook/method khác và toàn bộ kết quả gốc được giữ, không tự nộp bài.
