# 2026-12-11 — Tiếp tục CIRR Top 8 với prompt direct yêu cầu căn cứ khi phán âm

- **Người chạy** Codex qua tài khoản Kaggle `ducphuc16`.
- **Câu hỏi** Theo dõi độ phủ và phán quyết trên ảnh đích khi prompt direct yêu cầu trích điều kiện bị vi phạm từ câu modification.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** 120 query CIRR train, 960 cặp 6+2 của lô Phúc 03. Danh sách query, cặp, ảnh đích và ID nguồn khớp bundle khóa.
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, cạnh ảnh tối đa 672 px và trần 900 token ở mỗi lượt. Lượt ID nguồn dùng prompt và bộ kiểm của pilot. Prompt direct yêu cầu câu trích và một quan sát ảnh cho nhãn B, giữ định dạng A/B/U và phần giải thích một dòng.
- **Phần cứng yêu cầu** RTX PRO 6000 trong Generalist Gaming Agent, Internet Off, private, timeout 6 giờ. Quota Phúc trước khi khởi chạy là 5,53 giờ GPU.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false`. Nhãn dùng cho rà soát offline.

## Lệnh đã chạy

```powershell
python -m unittest discover -s tests -v
python kaggle/build_cir_candidate_judge.py --sourced-full
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-rebuild/phuc/phuc-03 --accelerator NvidiaRtxPro6000 --timeout 21600
```

## Trạng thái

75 test đạt, 3 test bỏ qua do thiếu dependency. Kiểm tra 10 bundle xác nhận prompt và ID nguồn giống bundle trước, với trần 900 token cho mỗi lượt. Phúc 03 phiên 1 hoàn thành 960 cặp. SHA-256 các artifact trong ZIP khớp manifest và 960 `pair_id` đều duy nhất. [Log Phúc 03](https://www.kaggle.com/code/ducphuc16/cirr-judge-32b-sources-top8-direct-phuc-03/versions/1/log) · [Lô 245 cặp](2026-12-11-cirr-candidate-judge-sources-top8-direct.md#chấm-lại-245-cặp-chạm-trần-token)

## Kết quả Phúc 03

| Độ đo | Kết quả |
| --- | ---: |
| Qua bộ kiểm lượt ID nguồn | 356/960 (37,08%) |
| Chuyển direct do lỗi lượt đầu | 604 |
| Chuyển direct do `uncertain` lượt đầu | 15 |
| Direct trả `A` / `B` / `U` hợp lệ | 202 / 402 / 7 |
| Direct sai định dạng | 8 |
| Phán quyết direct bằng xác suất | 15 |
| Direct chạm trần 900 token | 2 |
| Nhãn cuối dương / âm | 341 / 619 |
| `target_hard` bị chấm âm trước quy tắc giữ nhãn | 44/99 (44,44%) |
| `target_soft=1.0` bị chấm âm trước quy tắc giữ nhãn | 42/95 (44,21%) |
| `target_soft=0.5` bị chấm âm | 5/5 |
| Thời gian đo | 9.732,11 giây |

Tỷ lệ đối chiếu ở ba lô v1 là 163/283 (57,60%) cho `target_soft=1.0` trên các cặp có phán quyết, và 14/18 (77,78%) bị chấm âm trong nhóm `0.5`. Phúc 03 dùng tập query khác, prompt direct mới và trần 900 thay cho 96 token ở direct. Số liệu đo theo lô và chưa cô lập tác động của prompt. Bảng theo từng cặp nằm trong `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/`.
