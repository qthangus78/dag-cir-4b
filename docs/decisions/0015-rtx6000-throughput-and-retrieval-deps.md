# ADR0015 — Dependency retrieval offline và thông lượng RTX6000

- Ngày:10/12/2026.
- Trạng thái: đã sửa lỗi v1 và xác nhận policy trên96GB bằng lượt v2; chưa chứng minh tối ưu toànGPU.

**Cập nhật thực nghiệm:** v2 đã hoàn tất trên96GB, chọnbatch512,49,609GiBpeakallocated,27,642cặp/s, khôngOOM. [Review đầy đủ](../experiments/2026-12-10-bge-qwen-full-val-v2-kaggle-review.md). Quyết định/tham số dưới đây giữ nguyên để truy vết; chưa tối ưu thêm hoặc suy điểm testẩn.

Lượt fullval v1 nạp BGE và Qwen đúng weights nhưng Qwen warmup lỗi thiếu `qwen_vl_utils`; teacher overlay không cần dependency này nên không có nó. Không đổi teacher lock hoặc yêu cầu upload deps mới: cài extras có pin từ wheelhouse cirr-runtime hiện có và kiểm import trong subprocess cùng PYTHONPATH trước khi chạy gallery.

Theo yêu cầu người dùng, thêm rule `.agents/rules/rtx6000-performance.md` và liên kết từ AGENTS.md. Ưu tiên thông lượng thực tế, batch lớn/gom query, không cấp phát giả hoặc đổi phương pháp để lấp96GB.

Thay batching v1 (gallery32, rerank8 theo query) bằng gallery256 và cross-query rerank. Thử16/32/64/128/256/512 bằng input, chỉ dựa throughput/VRAM, không nhãn hoặc chất lượng output. Chọn batch có pairs/s cao nhất trong target allocated86GiB/free6GiB; đó là mục tiêu calibration, không bảo đảm mọi input sau đó. OOM chỉ split, giữ thứ tự và cộng failure/cleanup vào throughput; batch1 OOM dừng.

Giữ BGE native, pixel/prompt/model revision/Top50/fusion và tổng2.555.148.545 tham số. No fallback/training/PinPoint/submission. Phép tính batch khác có thể đổi floating-point; không coi byte-identical batch1/8. Không tuyên bố throughput hoặc mứcVRAM96GB trước run thật. Calibration/warmup tách riêng; latency mixed query phải được gọi completion span và không so trực tiếp serial latency.

`score_candidates` giữ API và cùng prompt, chuyển sang `score_pairs` để cho phép nhiều query trong một forward. Không thêm neural model hoặc tăng cap4B. Source snapshot/hash gồm helper OOM thực được gọi. Giữ nguyên ZIP lỗi làm bằng chứng; không thay kết quả cũ bằng kết quả sửa.
