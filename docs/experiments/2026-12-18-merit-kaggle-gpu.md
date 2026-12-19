# 18/12/2026 — Kiểm tra cấp GPU Kaggle cho LoRA MERIT

- **Người chạy** Codex theo yêu cầu của Phúc, commit `e1a758c`, cây có thay đổi trên `phuc/verifier-lora`.
- **Mục tiêu** Kiểm tra máy chạy thực có RTX PRO 6000 và BF16 trước khi train [verifier MERIT](../decisions/0013-merit-pairwise-lora.md).
- **Cấu hình** `configs/merit_pairwise_lora.yaml`, Qwen3-VL-Reranker-2B, BF16, một cặp mỗi bước con, tích lũy 8. Dự kiến dùng 1.564 truy vấn train và 174 dev từ [gói 18/12](2026-12-18-merit-lora-preflight.md).
- **Lệnh** Các thư mục đẩy được dựng cục bộ trong outputs, dùng chế độ riêng tư, không gắn cuộc thi. Notebook train bổ sung kiểm tra thiết bị ở cell đầu.

```powershell
kaggle kernels push -p outputs/kaggle_merit/cs419-merit-pairwise-lora --accelerator NvidiaRtxPro6000 --timeout 14400
kaggle kernels push -p outputs/kaggle_merit/cs419-merit-device-check --accelerator NvidiaRtxPro6000 --timeout 300
```

## Kết quả

| Lượt | Internet | Quan sát |
| --- | --- | --- |
| [Train v1](https://www.kaggle.com/code/tnina2612/cs419-merit-pairwise-lora/versions/1/log) | Bật | Dừng vì kiểm tra CUDA và BF16 không đạt. Không có tên thiết bị trong log. |
| [Kiểm tra thiết bị](https://www.kaggle.com/code/tnina2612/cs419-merit-device-check/versions/1/log) | Tắt | Hoàn tất. PyTorch 2.11.0+cu130 và nvidia-smi cùng nhận hai Tesla T4, compute capability 7.5. |
| [Train v2](https://www.kaggle.com/code/tnina2612/cs419-merit-pairwise-lora/versions/2/log) | Bật | Metadata ghi NvidiaRtxPro6000 nhưng nvidia-smi ghi No devices found, PyTorch báo lỗi khởi tạo CUDA. |
| [Train v3](https://www.kaggle.com/code/tnina2612/cs419-merit-pairwise-lora/versions/3/log) | Bật | PyTorch và nvidia-smi cùng xác nhận hai Tesla T4. Dừng do sai loại GPU. |

Log cục bộ lưu trong `outputs/kaggle_merit/results/`. Các lượt trên chưa tải dữ liệu train, không nạp model, không dùng fallback, không sinh checkpoint hoặc kết quả hợp lệ để nộp. Không có số đo chất lượng hay hiệu năng truy hồi.
