# 2026-12-28 — LoRA V11 học danh sách 32 ảnh của Qwen 8B

- **Người chạy:** Thắng (tài khoản Kaggle `thngtrnnhquc`).
- **Câu hỏi / giả thuyết:** Giữ công thức V10 nhưng học nhiều câu hơn và danh sách dài hơn thì có xếp hạng tốt hơn trên 1.403 câu val không? Thiết kế ở [ADR 0028](../decisions/0028-reranker-lora-v11.md).
- **Commit:** `3c1e677` (bẩn). SHA-256 nguồn `d5acbd9a5463b02bfd638a813dd088d4f3581eccd1e5a40ccead663f09415bf9`.
- **Config:** [reranker_lora_v11.yaml](../../configs/reranker_lora_v11.yaml), không ghi đè.
- **Dữ liệu / split:** Train 9.749 câu, 325.395 cặp, giữ riêng 160 câu đo KL. Gói train SHA-256 `09ff7499…`, gói đánh giá `cad00b86…`. Đánh giá trên `data/cir/val` (1.403 câu, 62.434 ảnh), sau đó báo cáo 1.000 câu PinPoint cố định.
- **Phần cứng:** 1 × RTX PRO 6000, BF16, Internet tắt, giới hạn 32.400 giây. Số đo thật: TODO.
- **Chế độ model:** TODO.
- **Trạng thái xuất:** `valid_for_submission: false` vì đây là lượt train và đo trên validation.
- **Phạm vi báo cáo:** Đang chạy, chưa có kết quả. 2.565 câu train do Claude viết lại, TA chưa xác nhận, nên chưa được nộp. Xem [ADR 0028](../decisions/0028-reranker-lora-v11.md#hệ-quả).

## Lệnh đã chạy

```powershell
python -B kaggle/build_v11_pack.py
kaggle datasets create -p outputs/reranker_lora_v11/train --keep-tabular
kaggle datasets create -p outputs/reranker_lora_v11/eval --keep-tabular
python -B kaggle/build_reranker_lora_v11.py
kaggle kernels push -p outputs/reranker_lora_v11/cs419-reranker-lora-v11 --accelerator NvidiaRtxPro6000 -t 32400
```

[Notebook riêng tư, phiên 1](https://www.kaggle.com/code/thngtrnnhquc/cs419-reranker-lora-v11). Bản tải lại khớp cả năm cell mã cục bộ. Trước khi đẩy, 345 unit test và demo CPU đều qua.

## Kết quả

TODO sau khi notebook kết thúc.
