# ADR0024 — BGE100+Qwen public submission trên RTX6000 offline

- Ngày: 2026-12-11
- Trạng thái: Đã chuẩn bị; chờ người dùng chạy test/chốt source/đóng gói/GPU.

## Bối cảnh

T4x2 public chậm; người dùng yêu cầu tận dụng RTX PRO6000 và tạo output để nộp
Codabench. Lượt RTX BGE100 val đã hoàn tất418.100cặp,27,779cặp/s,0OOM,
peakallocated50,175GiB với batch512; xem [review](../experiments/2026-12-11-bge-depth-fullval-kaggle-review.md).
RTX tài khoản này bắt buộc Internet OFF; vLLM vẫn chưa có wheelhouse offline/parity GPU.

## Quyết định

Chạy inference **mới** trên đúng public CSV/ID, không đổi ID hay cờ output validation cũ.
BGE Top100 → Qwen HF → alpha0,68 → output50; BF16, raw instruction, pixel4096..262144,
không head/gate/teacher/train/clone penalty. Models/revisions/licenses giữ nguyên, tổng
**2.555.148.545param** gồm indexing; exact audit trước export, không fallback.

Tái dùng4Input: code public mới + CIRR + teacher-deps + cirr-runtime cũ. Code Input
`cirr_code.zip` version2 chứa public_inputs.b64/source/public_origin; notebook khóa hash
origin để không ghép nhầm code validation. ZIP CSV gốc được bọc base64 để không bị import
Dataset xử lý như archive lồng; runtime giải mã nguyên byte và kiểm SHA256 trước đọc,
không repack CSV hoặc bỏ kiểm integrity. Toàn bộ pip offline no-index, HF offline và
weights từ manifest runtime; không Clipstral/vLLM/SDK inference service.

Runner public hỗ trợ1device RTX; T4 mặc định giữ2device. BGE gallerybatch128, CPUthreads8
như run đã đo. Unload backbone trước scorer; mixed-query batching, không load model
từng query. Thử128/256/512/768/1024, chọn throughput cao nhất trong allocated≤86GiB/free≥6GiB.
Probe lấy cặp trải đều toàn public theo vị trí (`sample_evenly:true`), không nhãn và
không đổi thứ tự inference. 768/1024 là probe mới; OOM probe dừng tăng và giữ size hợp lệ trước, OOM inference chia
batch giữ input/order/method. Không tăng resolution/token/model hoặc cấp phát giả để lấp VRAM.

Submission mode bắt buộc source commit sạch trước inference; generator preview từ source
bẩn không được chạy GPU. Người dùng chạy test, review/commit rồi Stage Package tạo
notebook và code Input **cùng snapshot** ở output mới. Agent không commit/upload.
ZIP thực sinh bằng checked_export: đủ4181ID/50IDunique/public gallery/no-reference,
exact audit≤4B, CSV roundtrip và check_export; chỉ submission.csv trong ZIP riêng.
Local labels/metrics đọc sau khi predictions/export cố định; không phải điểm Codabench.

## Hệ quả

Không hứa nhanh hơn run cũ hay đầy96GB chỉ từ cấu hình; policy thực đo sẽ chọn batch.
Rerank wall/load/warmup/calibration/indexing tách riêng, VRAM allocated/reserved/free và
OOM/counters/ETA log trực tiếp. Latency completion span không phải online serial latency.
Kiểm đúng phase đang mở và preflight artifact sau chạy trước khi nhóm trưởng upload.
Không thay điểm/cờ của experiment đã chạy để nộp và không tự upload nhiều phương pháp.
