# Fusion V2 với Qwen LoRA và hard negative

Dùng epoch 2 khi ưu tiên lấy đủ ứng viên cho verifier. LoRA chỉ thay nhánh Qwen gốc của [Fusion V2](../fusion_v2/README.md). Nhánh Skills, BGE và index Qwen giữ nguyên.

| Epoch | Qwen riêng R@50 | Fusion R@1 | Fusion R@15 | Fusion R@50 | Đúng top 50 |
|---|---:|---:|---:|---:|---:|
| 0 | 96,99% | 51,95% | 92,92% | 97,92% | 4.094 |
| 1 | 97,08% | 51,64% | 92,87% | 97,99% | 4.097 |
| 2 | 96,96% | 51,76% | 92,97% | **98,09%** | **4.101** |
| 3 | 96,89% | 51,71% | 92,80% | 98,01% | 4.098 |
| 4 | 96,96% | 51,66% | 92,90% | 98,04% | 4.099 |

## Cách chạy

1. Nếu có gói replay của Huy, chạy [lệnh CPU](../README.md#chạy-lại-fusion-trên-cpu) với `--epoch 2`. Muốn kiểm tra Qwen riêng, xem cột `query` của `ranks.csv` hoặc chạy thêm epoch 1. Epoch 1 tốt nhất cho Qwen LoRA chạy riêng trong bốn epoch đã thử.
2. Để tự tạo dữ liệu ghép, chuẩn bị các đầu vào [Fusion V2](../fusion_v2/README.md). Có thể bỏ qua lượt `EXPORT_BASE` vì notebook LoRA đã ghi cả `epoch_0`.
3. Để tự train, thêm CIRR, index Qwen và `train_features.npz` của BGE adapter vào [train_qwen.ipynb](train_qwen.ipynb), rồi Run All trên GPU. Notebook lưu `qwen_lora_1.pt` đến `qwen_lora_4.pt` và `qwen_lora.npz` chứa top 100 của epoch 0 đến 4.
4. Nếu đã có đủ bốn file `.pt`, dùng [eval_qwen.ipynb](eval_qwen.ipynb) với bốn file đó, CIRR val và index Qwen. Chỉ thêm một bộ trọng số cùng lượt train. Notebook kiểm tra revision, rank, alpha và độ khớp cosine rồi tái tạo `qwen_lora.npz`. Không cần mã hóa lại gallery.
5. Đặt `qwen_lora.npz` cạnh các đầu vào fusion và chạy bước 1. Kết quả cho Phúc nằm trong `outputs/huy/epoch_2/top50.jsonl`.

## Chi tiết huấn luyện

Lấy 1.536 câu CIRR train với seed 419. BGE chọn hai ảnh dễ nhầm nhất trong bốn ảnh cùng nhóm sau khi loại ảnh gốc và đáp án. Có 3.952 ảnh train phân biệt trong tập con. Khi tính loss, gộp tất cả đích và ảnh âm trong batch rồi loại ID trùng. Không dùng nhãn val để train.

LoRA hạng 16, alpha 32 đặt trên `language_model.layers[-1].mlp.down_proj`. Chỉ huấn luyện hai ma trận A và B bằng AdamW, learning rate 0,0003, nhiệt độ 0,04, batch 64. Checkpoint lưu A, B và metadata riêng, dùng loader trong notebook. Không nạp trực tiếp bằng PEFT.

SHA-256 của `qwen_lora_2.pt` gốc là `60f92b7559f6aa151ca0088dfc45a74e9d39e500f5ec017fddfda3fd66b810e0`. Trọng số và dữ liệu chạy được chia sẻ riêng theo quy ước repo.

So với epoch 0, epoch 2 giúp 11 câu vào lại top 50 và đẩy 4 câu ra, đồng thời giảm 8 câu đúng top 1. Trên 873 câu kiểm tra nội bộ chỉ thêm một câu đúng top 50. Cần đánh giá độc lập trước khi chọn cấu hình cuối.
