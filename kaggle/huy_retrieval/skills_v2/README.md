# Qwen Skills V2

Dùng [qwen_skills.ipynb](qwen_skills.ipynb) nếu chỉ muốn chạy Qwen3-VL-Embedding-2B. Dùng [hướng dẫn chung](../README.md) để chuẩn bị CIRR val và index Qwen. Bật GPU, chạy toàn bộ notebook. Đặt `EXPORT_BASE = False` trong cell cuối nếu chỉ cần Skills.

| Qwen riêng | R@1 | R@15 | R@50 | Đúng top 50 |
|---|---:|---:|---:|---:|
| Gốc FP16 | 48,19% | 90,36% | 96,99% | 4.055 |
| Skills V1 | 48,31% | 90,41% | 97,06% | 4.058 |
| Skills V2 | 47,74% | 90,86% | 97,18% | 4.063 |

Notebook giữ ảnh và câu gốc. Hướng dẫn chung yêu cầu kết hợp các thay đổi vào cùng một cảnh. Từ khóa kích hoạt thêm quy tắc về loại bỏ, số lượng, vị trí, góc nhìn, thuộc tính, hành động, chi tiết, bối cảnh và đại từ. Có 3.708/4.181 câu kích hoạt ít nhất một nhóm. So với V1, V2 đưa thêm 18 câu vào top 50 và làm mất 13 câu, đồng thời giảm 24 câu ở top 1.

- `v2.npz` lưu `query_ids`, `ids` và ma trận `v2` gồm 4.181 × 100 vị trí trong `ids`, đã loại ảnh tham chiếu. Lấy `ids[v2[i, :50]]` để xem top 50 của câu thứ i với mảng NumPy.
- `instructions.jsonl` giúp kiểm tra quy tắc theo câu.
- `base.npz` là lượt Qwen gốc bổ sung cho [Fusion V2](../fusion_v2/README.md). Bật `EXPORT_BASE` để tạo file này nếu chưa có `qwen_lora.npz`.

Query dùng FP16, batch 8 và tối đa 262.144 pixel. Gallery giữ nguyên từ lượt mã hóa BF16. Không dùng nhãn để chọn quy tắc khi suy luận.
