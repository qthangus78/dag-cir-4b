# 19/12/2026 — LoRA xếp cặp trên MERIT

Phúc yêu cầu, Codex chạy [notebook riêng tư v4](https://www.kaggle.com/code/tnina2612/cs419-merit-pairwise-lora/versions/4/log) để kiểm tra liệu adapter có tăng tỷ lệ xếp đúng cặp so với Qwen gốc. Gửi ngày 18/12, hoàn tất ngày 19/12 giờ Việt Nam. Nhánh phuc/verifier-lora tại `e1a758c`, cây có thay đổi. Các tệp Python và YAML tải về khớp mã tại máy. SHA-256 notebook trước khi đẩy là `f670a7bbfa5f2c8cbd8e0647e79b3b422cae4853841b0c588fb2e49419974181`.

## Thiết lập

- [MERIT hai ảnh](2026-12-18-merit-lora-preflight.md), không lấy mẫu truy vấn CIRR. Dùng [cấu hình LoRA](../../configs/merit_pairwise_lora.yaml) và verifier của Shared Qwen, không ghi đè siêu tham số. Rank 8, alpha 16, dropout 0,05, learning rate 1e-5, một epoch, một cặp mỗi truy vấn, tích lũy 8, seed 42.
- GPU NVIDIA RTX PRO 6000 Blackwell Server Edition, PyTorch 2.11.0+cu130. Trọng số gốc BF16, adapter FP32. Gắn Generalist Gaming Agent, tắt Internet, không nộp kết quả. Dùng ZIP đã kiểm SHA-256 và wheel từ tnina2612/cs419-merit-offline-inputs v1 cùng checkpoint từ tnina2612/cs419-shared-qwen-inputs.
- `fallback_mode: false`, `valid_for_submission: false` vì đây là nghiên cứu verifier riêng. Auditor đếm 2.127.532.032 tham số verifier và 1.605.632 tham số LoRA. Cộng dự phòng 1.409.410.048 tham số decoder Stage 1 thành 3.538.547.712.

```powershell
kaggle kernels push -p outputs/kaggle_merit/cs419-merit-offline-inputs --timeout 1800
kaggle kernels push -p outputs/kaggle_merit/merit-rtx --accelerator NvidiaRtxPro6000 --timeout 14400
kaggle kernels output tnina2612/cs419-merit-pairwise-lora -p outputs/kaggle_merit/results/v4 -o
```

## Kiểm tra nhanh

8 câu train, 2 dev, 8 cặp đánh giá. Một bước optimizer trong 1,56 giây. Tỷ lệ xếp đúng cặp 62,5% trước và sau. Lượt đầy đủ khởi tạo lại từ model gốc.

## Lượt đầy đủ

1.564 câu train và 174 câu dev. Tính trung bình theo truy vấn trên 1.231 cặp, hòa tính nửa điểm.

| Verifier | Pairwise loss dev | Tỷ lệ xếp đúng cặp |
| --- | ---: | ---: |
| Gốc | 0,589557 | 72,7407% |
| LoRA | 0,541626 | 72,7302% |

Train mất 271,52 giây, loss train 0,551632. VRAM đỉnh do PyTorch cấp phát 8,96 GiB. Không lập index hay đo độ trễ truy hồi. Loss dev giảm nhưng tỷ lệ xếp đúng cặp giảm 0,0105 điểm phần trăm. Chưa có bằng chứng cải thiện thứ hạng. Không suy ra mAP@10 hay tác động của tỷ lệ CIRR từ phép đo này.

Đã đối chiếu split.json với preflight và hai SHA-256 của adapter với run.json trong `outputs/kaggle_merit/results/v4/merit_full/`. SHA-256 trọng số là `d83f303125a0c7f555e44a8579fd29fbfe5cc0cf24c43ae7c6a3e90dc0a6a7f2`.
