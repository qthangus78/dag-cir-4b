# 19/12/2026 — Trộn CIRR train vào MERIT khi học BCE

Phúc yêu cầu, Codex chạy [notebook train v1](https://www.kaggle.com/code/tnina2612/cs419-bce-cirr-mix/versions/1/log). Mục tiêu là đo ảnh hưởng của tỷ lệ CIRR khi cố định ngân sách cập nhật. Commit `70f93de`, cây có thay đổi, mã nhúng SHA-256 `e77af74bf35751d21310bebb2df70ced0eded9ac9e1f941fba861ce2f309057e`. Mã nguồn được ghi nhận sau đó trong `7548ba4`.

## Thiết lập

- [Gói train 18/12](2026-12-18-merit-lora-preflight.md), [cấu hình](../../configs/merit_pairwise_lora.yaml), Qwen3-VL-Reranker-2B, LoRA rank 8, alpha 16, dropout 0,05, learning rate 1e-5. Mỗi lượt bắt đầu từ trọng số gốc. Dùng `--loss bce --epochs 3` và truyền rõ `--cirr-percent` bằng 0, 5, 10 hoặc 20.
- Seed 42. Mỗi epoch 1.564 câu, một cặp mỗi câu, tích lũy 8, 196 bước cập nhật, tổng 588 bước mỗi lượt. Chọn cố định các vị trí thay thế theo tập con lồng nhau, dùng luồng ngẫu nhiên khác để xáo từng epoch. Chọn cặp theo seed, epoch và ID câu. Vì cách lấy cặp đã đổi, lấy 0% trong cùng lượt làm đối chứng.
- MERIT lấy đích phát hành và âm khó đã ghi. CIRR dùng riêng train, lấy target_hard và âm trong img_set sau khi loại ảnh tham chiếu, đích và target_soft từ 0,5. Chặn ảnh trùng SHA-256 với MERIT dev. Giữ split chính thức CIRR, có giới hạn về trùng pixel giữa các split như [ghi chú dữ liệu](../research/external-cir-import.md).
- GPU NVIDIA RTX PRO 6000 Blackwell Server Edition, BF16, adapter FP32. Không fallback. Chế độ nghiên cứu `valid_for_submission: false`, ngân sách 3.538.547.712 tham số kể cả dự phòng Stage 1.

```powershell
py -3.14 kaggle/build_bce_mix.py
kaggle kernels push -p outputs/bce_mix/cs419-bce-cirr-mix --accelerator NvidiaRtxPro6000 --timeout 21600
kaggle kernels output tnina2612/cs419-bce-cirr-mix -p outputs/bce_mix/train -q
```

## Kết quả MERIT dev

Tỷ lệ xếp đúng cặp (%) trên 174 câu, 1.231 cặp. Tính trung bình từng câu rồi lấy trung bình chung. Gốc đạt 72,74%. Loss dev dùng pairwise cho mọi lượt.

| CIRR | Số câu CIRR | E1 | E2 | E3 | Loss E3 | Train (giây) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 74,52 | 73,56 | 74,09 | 0,5081 | 815,62 |
| 5% | 78 | 73,83 | 73,45 | 74,36 | 0,5106 | 801,61 |
| 10% | 156 | 74,51 | 73,60 | 74,53 | 0,5138 | 789,15 |
| 20% | 313 | 74,35 | 74,14 | 74,47 | 0,5173 | 760,65 |

VRAM đỉnh khoảng 8,97 GiB. Xác minh bộ chia và SHA-256 của 12 checkpoint. Mức 10% dẫn về tỷ lệ đúng E3, nhưng loss thấp nhất ở 0%. Xem [phép đo truy hồi CIRR val](2026-12-20-bce-cirr-val.md) với E3 cố định.
