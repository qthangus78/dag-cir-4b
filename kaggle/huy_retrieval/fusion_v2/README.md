# Fusion V2

Dùng khi ưu tiên ảnh ở vị trí đầu. Bản này giữ Qwen gốc và Qwen Skills V2, đồng thời dùng BGE có adapter. Không cần train LoRA cho Qwen.

| Cấu hình | R@1 | R@15 | R@50 | Đúng top 50 |
|---|---:|---:|---:|---:|
| Fusion V1 | 51,49% | 92,82% | 97,90% | 4.093 |
| Fusion V2 | 51,95% | 92,92% | 97,92% | 4.094 |

## Tạo đầu vào

1. Chạy [Qwen Skills V2](../skills_v2/README.md) với `EXPORT_BASE = True` để lấy `v2.npz` và `base.npz`. Nếu có `qwen_lora.npz`, dùng `epoch_0` của file đó thay cho `base.npz`.
2. Chạy [bge_top100.ipynb](bge_top100.ipynb) với CIRR. Lấy `cirr_bge/full/<lượt chạy>/image_text.jsonl`. Chỉ sử dụng nhánh ảnh + chữ. Hai file index BGE thuộc không gian khác, giữ riêng khỏi index Qwen.
3. Chạy [bge_adapter.ipynb](bge_adapter.ipynb) với CIRR train và val. Notebook huấn luyện adapter BGE trên 28.225 câu train. Lấy `adapter.npz` với khóa `hard_3`. Giữ `hard_3.pt` cho suy luận sau này và `train_features.npz` để [train LoRA](../fusion_lora/README.md).
4. Chạy [lệnh CPU](../README.md#chạy-lại-fusion-trên-cpu) với `--epoch 0`. Kết quả mong đợi trên đầu vào gốc là 2.172 câu đúng top 1 và 4.094 câu đúng top 50.

## Cách ghép

Tập ứng viên là hợp top 100 Skills và top 100 BGE gốc. Hai nhánh còn lại chỉ cộng điểm cho ứng viên đã có. Mỗi phiếu xếp hạng có giá trị `1 / (10 + hạng)`, bắt đầu từ 1. Ảnh ngoài danh sách nhận 0 ở nhánh đó.

- Qwen gốc và Qwen Skills mỗi nhánh có trọng số 1.
- BGE adapter epoch 3 có trọng số 0,75. BGE gốc đóng góp 0,25 nhân cosine sau khi chuẩn hóa min–max trong top 100 rồi chia 11.
- Nhân tổng với `exp(-0.25 × sim_ref - mean_sim_top10)`. Hai độ tương đồng lấy từ gallery Qwen, lần lượt so với ảnh tham chiếu và trung bình với 10 ảnh đầu của Skills. Sắp xếp giảm dần và lấy 50 ảnh.

Trên 873 câu kiểm tra nội bộ, cả V1 và V2 đều đúng 857 câu ở top 50. Lợi ích rõ nhất của V2 trong thí nghiệm này là top 1.
