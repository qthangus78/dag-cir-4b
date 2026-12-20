# 19/12/2026 — So sánh BCE, Hybrid và Pairwise trong ba epoch

Phúc yêu cầu, Codex chạy [notebook Kaggle v5](https://www.kaggle.com/code/tnina2612/cs419-merit-pairwise-lora/versions/5/log) để kiểm tra ảnh hưởng của hàm loss và số epoch. Nhánh phuc/verifier-lora, commit `e1a758c`, cây có thay đổi. SHA-256 notebook trước khi đẩy là `bbda22f915741f9e4a5611bc04fe1a31999c5852dbcaa1a486d32192c33bff58`. Đã so nội dung Python và YAML tải về với bản cục bộ.

## Thiết lập

- Dùng [bộ chia MERIT](2026-12-18-merit-lora-preflight.md) gồm 1.564 câu train, 174 câu dev nội bộ, 1.231 cặp đánh giá. Không lấy mẫu CIRR. Mỗi lượt khởi tạo riêng từ Qwen3-VL-Reranker-2B gốc. Cùng seed 42 và cùng thứ tự lấy một cặp ngẫu nhiên mỗi câu mỗi epoch.
- [Cấu hình](../../configs/merit_pairwise_lora.yaml) với `--epochs 3`, lần lượt `--loss bce`, `--loss hybrid --bce-weight 0.3`, `--loss pairwise`. BCE lấy trung bình loss cho ảnh dương và âm trên logit yes trừ no. Hybrid cộng 30% BCE với 70% Pairwise. Optimizer giữ trạng thái giữa các epoch của cùng lượt. Đánh giá và lưu adapter cuối mỗi epoch.
- NVIDIA RTX PRO 6000 Blackwell Server Edition, BF16 và LoRA FP32, tích lũy 8 cặp. Rank 8, alpha 16, dropout 0,05, learning rate 1e-5. Chạy riêng tư, Internet tắt, gắn Generalist Gaming Agent và dùng cùng đầu vào offline với [v4](2026-12-19-merit-pairwise-lora.md). Không nộp kết quả.
- Cả ba lượt đều có `fallback_mode: false` và `valid_for_submission: false` do đây là nghiên cứu verifier riêng. Ngân sách 3.538.547.712 tham số gồm 1.605.632 tham số LoRA, có dự phòng decoder Stage 1.

```powershell
kaggle kernels push -p outputs/kaggle_merit/merit-3epochs --accelerator NvidiaRtxPro6000 --timeout 14400
kaggle kernels output tnina2612/cs419-merit-pairwise-lora -p outputs/kaggle_merit/results/v5 -q
```

Các lệnh train riêng trong [README](../../README.md#merit-pairwise-lora-for-the-holistic-verifier-research-only). Tệp tổng hợp là `outputs/kaggle_merit/results/v5/comparison.json`. Đã kiểm SHA-256 của cấu hình và trọng số adapter ở cả chín checkpoint, đối chiếu tất cả split.json với preflight.

## Kết quả

Tỷ lệ đúng tính trung bình từng truy vấn, hòa tính nửa điểm. Dùng chung pairwise loss trên dev cho mọi lượt. Loss train chỉ so được giữa các epoch của cùng mục tiêu.

| Mục tiêu | Epoch | Loss train | Pairwise loss dev | Tỷ lệ đúng dev |
| --- | ---: | ---: | ---: | ---: |
| Qwen gốc | 0 | — | 0,589557 | 72,7407% |
| BCE | 1 | 0,648262 | 0,557311 | 74,2420% |
| BCE | 2 | 0,581345 | 0,522831 | 74,0780% |
| BCE | 3 | 0,568549 | **0,509530** | 74,6746% |
| Hybrid | 1 | 0,583541 | 0,542895 | 72,9617% |
| Hybrid | 2 | 0,495813 | 0,526321 | 74,9432% |
| Hybrid | 3 | 0,485220 | 0,517095 | 74,2323% |
| Pairwise | 1 | 0,551506 | 0,543022 | 72,3822% |
| Pairwise | 2 | 0,457718 | 0,539669 | 74,8498% |
| Pairwise | 3 | 0,450111 | 0,533147 | **75,2157%** |

Thời gian train riêng lần lượt 819,37 giây, 815,15 giây và 808,81 giây. VRAM đỉnh PyTorch 8,96 GiB mỗi lượt. Không đo indexing hay độ trễ truy hồi.

Pairwise epoch 3 tăng 2,475 điểm phần trăm so với gốc và hơn Hybrid epoch 2 khoảng 0,27 điểm. BCE epoch 3 có loss dev thấp nhất. Một seed trên 174 câu chưa đủ kết luận phương pháp nào tổng quát hơn. Các kết quả epoch 1 của Pairwise giữa v4 và v5 lệch khoảng 0,35 điểm dù cùng seed, chưa xác định nguyên nhân. Cần đánh giá mAP@10 khi trộn điểm trên cùng shortlist CIRR val trước khi kết luận về truy hồi.
