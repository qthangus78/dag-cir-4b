# 2026-12-20 — BCE với ba tỷ lệ CIRR trên MERIT holdout

Phúc yêu cầu, Codex chạy [notebook riêng v1](https://www.kaggle.com/code/tnina2612/cs419-merit-holdout-bce). Đo khả năng truy hồi nhiều ảnh đúng khi thay tỷ lệ CIRR trong [tập train](2026-12-19-bce-cirr-mix.md). Giữ nguyên ba adapter LoRA cuối epoch 3. Không train lại, không dùng PinPoint.

- Git `6f60e67`, cây bẩn do các file Kaggle mới. SHA-256 gói mã `9bf4edb9178072e29fbd3daa5dc66214fa5e3b23fa14013210cd3b7fafd9261d`. Đã so mã băm adapter với từng run train.
- Dùng `configs/shared_qwen_huy_phuc.yaml`, Qwen3-VL-Embedding-2B, Qwen3-VL-Reranker-2B, BF16, batch index 32, batch verifier 25, fusion α = 0,8. Backend thực tế `numpy_exact_ip`. Mỗi tập dùng chung top 50 Stage 1, loại ảnh tham chiếu. Giữ thứ tự hai ảnh và caption gốc sau khi bỏ thẻ `<image>` và khoảng trắng hai đầu.
- NVIDIA RTX PRO 6000 Blackwell Server Edition. Mỗi cấu hình tính cả hai stage có 3.538.547.712 tham số. `fallback_mode=false`, `valid_for_submission=false` vì chỉ đánh giá tập con MERIT. Không xuất bài nộp.

## Kiểm tra tập đánh giá trước khi chạy

Khôi phục 80 câu đã khóa từ [MERIT fd1c52c](https://huggingface.co/datasets/WeiChow/merit/tree/fd1c52c3ce3f1d53f7781afa64f350564cece6e8) theo quota 33 chair, 32 table, 8 handbag và 7 backpack. Dùng 445 ID ảnh, gộp theo pixel còn 436 ảnh. SHA-256 của gói Kaggle là `69d38fd9872fce44cfdb83a18ca914f666d599488895bda35318173f8982e262`.

Đối chiếu 10.898 ID ảnh liên quan tới train của ba checkpoint phát hiện hai cặp trùng pixel khác ID. Ảnh đúng của `merit:test:253` trùng ảnh đúng của `merit:train:5230` trong split 0%. Tham chiếu của `merit:test:98` trùng âm khó của `merit:train:211` trong cả ba split. Đây là giao với danh sách ảnh của truy vấn train, chưa xác nhận từng ảnh được lấy mẫu vào batch. Kiểm tra bổ sung sau chạy trên 1.023 ID dev không phát hiện trùng pixel.

Dùng chung tập chính 78 câu, loại hai câu và bỏ ảnh trùng khỏi gallery trước khi lập index. Còn 283 ảnh gallery, 163 nhãn dương và 120 âm khó. Chạy riêng đủ 80 câu với 284 ảnh để đối chiếu. Tập này có giao pixel với train. Không dùng toàn bộ MERIT test hoặc 30 câu giày val.

## Tái lập

Lượt đầu lấy ảnh theo nhóm hàng Parquet và tính mã băm cục bộ. Lệnh đầu dưới đây gói lại các thao tác đó. Cần `data/CS419_CIR_train.zip` và đầu ra train trong `outputs/bce_mix/train`. Chỉ tạo dataset riêng khi chưa có.

```powershell
py -3.14 -X utf8 kaggle/prepare_merit_holdout.py
py -3.14 -X utf8 kaggle/build_merit_holdout.py
Push-Location outputs/merit_holdout
kaggle datasets create -p dataset --keep-tabular -q
Pop-Location
kaggle kernels push -p outputs/merit_holdout/cs419-merit-holdout-bce --accelerator NvidiaRtxPro6000 --timeout 7200
kaggle kernels output tnina2612/cs419-merit-holdout-bce -p outputs/merit_holdout/results/v1 -q
```

## Kết quả thực đo (%)

Đã tính lại thứ hạng từ điểm thô với `fuse_record` và kiểm tra metric của Stage 1 cùng cả ba bản fusion trên máy. Kết quả khớp `outputs/merit_holdout/results/v1/holdout/{clean,full}/metrics.json`.

| Tập | Phương pháp | Độ đo | @1 | @5 | @10 | @25 | @50 | NegRecall@10 ↓ | Overall (0–1) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 78 | Stage 1 | mAP | 44,87 | 46,77 | 49,70 | 51,68 | 52,13 | 34,77 | 0,5441 |
| 78 | Stage 1 | Recall | 30,04 | 59,87 | 69,42 | 86,41 | 96,15 | — | — |
| 78 | BCE 0% | mAP | 43,59 | 45,49 | 48,84 | 50,50 | 50,81 | 27,88 | 0,5433 |
| 78 | BCE 0% | Recall | 26,49 | 63,74 | 77,09 | 90,48 | 96,15 | — | — |
| 78 | BCE 10% | mAP | 42,31 | 46,58 | 49,94 | 51,22 | 51,58 | 28,31 | 0,5463 |
| 78 | BCE 10% | Recall | 26,09 | 64,75 | 79,22 | 89,20 | 96,15 | — | — |
| 78 | BCE 20% | mAP | 50,00 | 49,27 | 53,24 | 54,50 | 54,84 | 30,49 | 0,5818 |
| 78 | BCE 20% | Recall | 32,04 | 63,96 | 79,44 | 89,84 | 96,15 | — | — |
| 80 | Stage 1 | mAP | 46,25 | 47,89 | 50,62 | 52,66 | 53,10 | 36,40 | 0,5538 |
| 80 | Stage 1 | Recall | 31,17 | 60,88 | 69,77 | 86,75 | 96,25 | — | — |
| 80 | BCE 0% | mAP | 45,00 | 46,70 | 49,96 | 51,57 | 51,87 | 28,44 | 0,5538 |
| 80 | BCE 0% | Recall | 27,70 | 64,65 | 77,66 | 90,72 | 96,25 | — | — |
| 80 | BCE 10% | mAP | 43,75 | 47,67 | 50,94 | 52,19 | 52,54 | 28,85 | 0,5563 |
| 80 | BCE 10% | Recall | 27,31 | 65,63 | 79,74 | 89,47 | 96,25 | — | — |
| 80 | BCE 20% | mAP | 51,25 | 50,35 | 54,19 | 55,41 | 55,74 | 30,98 | 0,5910 |
| 80 | BCE 20% | Recall | 33,12 | 64,86 | 79,95 | 90,09 | 96,25 | — | — |

## Chênh lệch mAP@10 trên 78 câu

Bootstrap ghép cặp theo query, 10.000 mẫu, seed 0. Đơn vị điểm phần trăm. Khoảng tin cậy riêng từng cặp, chưa điều chỉnh cho nhiều phép so sánh hay biến thiên khi train lại.

| So sánh | Chênh lệch | CI 95% | Thắng / hòa / thua |
| --- | ---: | --- | --- |
| 10% so với 0% | +1,10 | [−0,13 đến +2,33] | 21 / 49 / 8 |
| 20% so với 0% | +4,40 | [+1,72 đến +7,60] | 26 / 44 / 8 |
| 20% so với 10% | +3,30 | [+0,82 đến +6,36] | 17 / 52 / 9 |
| 20% so với Stage 1 | +3,54 | [−3,26 đến +10,70] | 26 / 30 / 22 |

BCE 20% dẫn mAP@10 và Overall ở cả hai lượt. So với 0%, NegRecall@10 tăng 2,61 điểm, tức có nhiều âm khó trong top 10 hơn. Tập nhỏ và CI so với Stage 1 chứa 0. [CIRR val](2026-12-20-bce-cirr-val.md) chưa cho thấy lợi thế rõ của 20%. Giữ kết quả để báo cáo riêng theo tập, không dò thêm trên holdout.

## Chi phí

| Số câu | Index offline (s) | Stage 1 tổng (s) | Verifier + fusion TB (ms/câu) 0 / 10 / 20% | P95 (ms/câu) 0 / 10 / 20% |
| --- | ---: | ---: | --- | --- |
| 78 | 20,99 | 15,12 | 2598 / 2599 / 2599 | 2749 / 2745 / 2741 |
| 80 | 9,43 | 15,44 | 2606 / 2608 / 2608 | 2746 / 2750 / 2745 |

VRAM đỉnh do PyTorch cấp phát khi index 5,57 GiB, khi chạy verifier 7,75 GiB. Không đo riêng đỉnh RAM hệ thống hay đỉnh VRAM Stage 1. Lượt 80 câu chạy sau lượt 78 câu trong cùng tiến trình.
