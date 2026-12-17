# 2026-12-11 — Chấm lại 245 cặp direct chạm trần 96 token

- **Người chạy** Codex qua tài khoản Kaggle `thngtrnnhquc`.
- **Câu hỏi** Phán quyết và tỷ lệ sai định dạng thay đổi thế nào khi nâng trần direct từ 96 lên 900 token trên các cặp đã chạm trần cũ.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** 245 cặp CIRR train thuộc shortlist 6+2, gồm 68 từ Thắng 01, 86 từ Phúc 01 và 91 từ Phúc 02. Điều kiện chọn là `finish_reason: length` và `generated_tokens: 96`. SHA-256 danh sách `pair_id` đã sắp xếp là `a93ea54f0411b070e0956d2beb0c58c0971d4dfa6797b55c1a83be9d51d1cf23`.
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, ảnh tối đa 672 px. Mỗi cặp gọi direct một lần với trần 900 token và dùng cùng prompt v1. Tính một phân phối softmax ở độ chính xác kép cho token đầu để tránh sai số chuẩn hóa giữa A và B. Lưu phán quyết cũ và mới cùng xác suất để đối chiếu.
- **Phần cứng yêu cầu** RTX PRO 6000 trong Generalist Gaming Agent, notebook private, Internet Off, timeout 6 giờ. Quota Thắng trước lần đẩy là 4,06 giờ GPU.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false` vì dùng để đối chiếu phán quyết offline trên tập con đã chọn.

## Lệnh đã chạy

> Builder `kaggle/build_cir_direct_rejudge.py` và runtime `kaggle/cir_candidate_direct_rejudge.py` của lô 245 ca đã được dọn. Có thể xem cả hai tại commit `e1a758c`.

```powershell
python kaggle/build_cir_direct_rejudge.py
python -m unittest discover -s tests -v
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/direct-rejudge-245 --accelerator NvidiaRtxPro6000 --timeout 21600
```

## Kết quả

Kiểm thử cục bộ có 75 test đạt và 3 test bỏ qua do thiếu dependency. Bộ kiểm notebook xác nhận đúng 245 cặp và trần 900 token. Cả 245 cặp đều có phán quyết âm trước quy tắc giữ ảnh đích ở lượt v1. Kaggle nhận notebook phiên 1. [Log Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cirr-judge-32b-direct-rejudge-245/versions/1/log)

Đã tải `manifest.json`, `run_config.json` và `rejudged_pairs.jsonl` về `artifacts/kaggle/cirr-candidate-judge/direct-rejudge-245/verified-output/v1/`. SHA-256 của hai file dữ liệu khớp manifest và 245 `pair_id` đều duy nhất. Kết quả chỉ áp dụng cho các cặp đã chạm trần 96 token. [Output Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cirr-judge-32b-direct-rejudge-245/versions/1/output)

| Độ đo | Kết quả |
| --- | ---: |
| Cặp có nhãn cụ thể | 245/245 |
| Âm → âm trước quy tắc giữ ảnh đích | 244 |
| Âm → dương trước quy tắc giữ ảnh đích | 1 |
| Phản hồi chạm trần 900 token | 0 |
| Phản hồi sai định dạng | 47 (19,18%) |
| Phân xử bằng xác suất | 48 (19,59%) |
| Ảnh đích còn bị phán âm | 35/36 |
| Tổng token sinh | 35.531 |
| Token sinh trung bình / trung vị / lớn nhất | 145,02 / 114 / 686 |
| Thời gian nạp model | 691,69 giây |
| Thời gian toàn lô | 1.593,11 giây |

Cặp đổi sang dương là ảnh đích của query `cirr:train:31451`, pair `14072daddfdf9cb911a32119`. Lượt direct mới của cặp này sinh 38 token. Đỉnh VRAM PyTorch giữ trước là 69,30 GiB, trên RTX PRO 6000 Blackwell Server Edition có 94,97 GiB VRAM.
