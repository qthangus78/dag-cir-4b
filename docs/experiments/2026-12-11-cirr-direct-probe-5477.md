# 2026-12-11 — Đo token direct của Qwen3-VL 8B và 32B trên query 5477

- **Người chạy** Codex qua tài khoản Kaggle `thngtrnnhquc`.
- **Câu hỏi** Hai mô hình sinh bao nhiêu token, mất bao lâu và chấm ảnh đích thế nào với cùng prompt direct.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** Tám ảnh ứng viên của query CIRR train `cirr:train:5477`, giữ thứ tự shortlist 6+2. Lượt ID nguồn cũ từ chối 6/8 cặp và lượt direct cũ chấm âm ảnh đích. Đây là ví dụ khó để kiểm tra.
- **Cấu hình** Qwen3-VL 8B Instruct và Qwen3-VL 32B Instruct, Transformers BF16, batch 8, ảnh tối đa 672 px, trần 900 token. Chạy từng mô hình trên cùng một GPU. Cả hai dùng cùng prompt direct yêu cầu căn cứ ảnh khi phán âm và cùng quy tắc phân xử A/B từ token đầu. Ghi số token đầu vào và token sinh riêng cho từng ảnh.
- **Phần cứng yêu cầu** RTX PRO 6000 trong Generalist Gaming Agent, notebook private, Internet Off, timeout 6 giờ. Quota Thắng là 3,60 giờ GPU trước khi đẩy.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false` vì đây là thí nghiệm offline trên một query.

## Lệnh đã chạy

> Đây là lệnh lịch sử. Builder và thư mục notebook của probe 5477 không còn trong workspace.

```powershell
python kaggle/build_cir_direct_probe.py
python -m unittest discover -s tests -v
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/direct-probe-5477 --accelerator NvidiaRtxPro6000 --timeout 21600
```

## Kết quả

75 test đạt, 3 test bỏ qua do thiếu dependency. Kiểm tra notebook phiên 1 `cirr-direct-probe-5477-8b-32b.ipynb` xác nhận cùng tám ảnh cho cả hai model, trần 900 token và nhãn U giả lập được phân xử bằng xác suất.

Kaggle xác nhận đã hủy phiên 1 (`CANCEL_ACKNOWLEDGED`). Phiên này chưa cho số đo 8B/32B. Tám ứng viên sau đó được rà trực tiếp trên ảnh gốc.

Hai file nguồn của probe đã được chuyển vào [bản lưu cục bộ](../../outputs/artifact_archive/cleanup-2026-12-12/kaggle/). Để dựng lại notebook bằng lệnh trên, chép `build_cir_direct_probe.py` và `cir_candidate_direct_probe.py` từ bản lưu về `kaggle/`. Notebook đã dựng và ảnh rà vẫn nằm trong thư mục probe dưới `artifacts/kaggle/cirr-candidate-judge/`.
