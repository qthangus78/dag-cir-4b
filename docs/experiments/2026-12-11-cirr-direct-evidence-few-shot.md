# 2026-12-11 — Chấm CIRR Top 8 bằng Qwen32B với hai biến thể prompt trực tiếp

Nhóm thử yêu cầu mô hình nêu căn cứ khi chấm âm và thử thêm ba ví dụ minh họa cho các nhãn A, B và U. Cả hai lô đều có đủ nhãn cuối. Bảng dưới đếm ảnh đích chính thức bị chấm âm trước khi áp dụng quy tắc giữ nhãn ảnh đích.

| Lô | Truy vấn | Cặp có nhãn | Ảnh đích bị chấm âm |
| --- | ---: | ---: | ---: |
| Phúc 03, yêu cầu căn cứ | 120 | 960/960 | 44/99 (44,44%) |
| Phúc few-shot 01, thêm ba ví dụ | 116 | 928/928 | 45/97 (46,39%) |

Hai lô dùng các truy vấn khác nhau. Cần chấm lại cùng các cặp truy vấn–ảnh để xác định tác động riêng của ba ví dụ.

## Yêu cầu căn cứ khi chấm âm

- **Phiên chạy** tài khoản Kaggle `ducphuc16`.
- **Câu hỏi** Theo dõi độ phủ và phán quyết trên ảnh đích khi prompt direct yêu cầu trích điều kiện bị vi phạm từ câu modification.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** 120 query CIRR train, 960 cặp 6+2 của lô Phúc 03. Danh sách query, cặp, ảnh đích và ID nguồn khớp bundle khóa.
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, cạnh ảnh tối đa 672 px và trần 900 token ở mỗi lượt. Lượt ID nguồn dùng prompt và bộ kiểm của pilot. Prompt direct yêu cầu câu trích và một quan sát ảnh cho nhãn B, giữ định dạng A/B/U và phần giải thích một dòng.
- **Phần cứng yêu cầu** RTX PRO 6000 trong Generalist Gaming Agent, Internet Off, private, timeout 6 giờ. Quota Phúc trước khi khởi chạy là 5,53 giờ GPU.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false`. Nhãn dùng cho rà soát offline.

### Lệnh đã chạy

```powershell
python -m unittest discover -s tests -v
python kaggle/build_cir_candidate_judge.py --sourced-full
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-rebuild/phuc/phuc-03 --accelerator NvidiaRtxPro6000 --timeout 21600
```

### Trạng thái

75 test đạt, 3 test bỏ qua do thiếu dependency. Kiểm tra 10 bundle xác nhận prompt và ID nguồn giống bundle trước, với trần 900 token cho mỗi lượt. Phúc 03 phiên 1 hoàn thành 960 cặp. SHA-256 các artifact trong ZIP khớp manifest và 960 `pair_id` đều duy nhất. [Log Phúc 03](https://www.kaggle.com/code/ducphuc16/cirr-judge-32b-sources-top8-direct-phuc-03/versions/1/log) · [Lô 245 cặp](2026-12-11-cirr-candidate-judge-sources-top8-direct.md#chấm-lại-245-cặp-chạm-trần-token)

### Kết quả Phúc 03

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

## Thêm ba ví dụ A/B/U

- **Phiên chạy** Kaggle `ducphuc16`.
- **Mục tiêu** Thử ba ví dụ A/B/U minh họa thay đổi phụ có thể bỏ qua, dấu hiệu vi phạm nhìn thấy và chi tiết quyết định bị che.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** 116 query CIRR train và 928 cặp 6+2, lấy từ 120 query chưa phân cho phiên nào trong kế hoạch đã khóa. Còn bốn query chưa khởi chạy.
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, cạnh ảnh tối đa 672 px và trần 900 token mỗi lượt. `direct_few_shot: true` đưa ba ví dụ dạng văn bản vào prompt direct. Lượt ID nguồn giữ prompt, ID và validator của pilot. A/B được ghi từ token đầu và dùng để xử lý đầu ra U hoặc sai định dạng.
- **Phần cứng yêu cầu** NVIDIA RTX PRO 6000, Generalist Gaming Agent, private, Internet Off, timeout 9.900 giây. Quota Phúc trước khi chạy là 2,82 giờ.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false`. Đây là lần chấm đề xuất nhãn ngoại tuyến.

### Lệnh đã chạy

```powershell
python -m unittest discover -s tests -q
python artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-few-shot/stage_few_shot.py
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-few-shot/phuc-few-shot-01 --accelerator NvidiaRtxPro6000 --timeout 9900
```

### Trạng thái

76 test đạt, 3 bỏ qua. Bộ nạp xác minh 928 `pair_id` duy nhất và 1.016 ảnh liên quan. Bộ kiểm notebook đối chiếu danh sách query với 1.080 query đã giao phiên và xác nhận prompt direct là thay đổi duy nhất trong mô-đun chấm. Kaggle trả `RUNNING` cho phiên 1 sau khi rút tiêu đề về giới hạn 50 ký tự. [Log phiên few-shot](https://www.kaggle.com/code/ducphuc16/cirr-judge-32b-top8-direct-phuc-few-shot-01/versions/1/log)

### Kết quả v1

Kaggle xác nhận `COMPLETE`. Hậu kiểm ngày 12-12 xác minh đủ 928 cặp và 116 query theo kế hoạch, checksum ZIP và manifest `complete`. GPU thực tế là RTX PRO 6000 Blackwell Server Edition. [Output v1](https://www.kaggle.com/code/ducphuc16/cirr-judge-32b-top8-direct-phuc-few-shot-01/versions/1/output) · [Đối chiếu toàn bộ cohort](2026-12-12-cirr-train-label-review.md#độ-phủ-trên-1200-truy-vấn)

| Độ đo | Kết quả |
| :--- | ---: |
| Source-ID hợp lệ / có nhãn cụ thể | 358 / 350 trên 928 |
| Lỗi checklist / JSON lỗi / hợp lệ nhưng `uncertain` | 539 / 31 / 8 |
| Direct A / B / U / sai định dạng | 204 / 342 / 13 / 19 |
| Direct phân xử bằng xác suất thành âm | 32/578 |
| Source-ID / Direct chạm trần | 31 / 0 |
| Nhãn cuối dương / âm | 320 / 608 |
| `target_hard` bị chấm âm | 45/97 (46,39%) |
| `target_soft=1.0` bị chấm âm | 45/92 |
| `target_soft=0.5` bị chấm âm | 3/3 |
| Thời gian toàn lô, giây | 9.805,63 |
| VRAM giữ đỉnh, GiB | 76,78 |

Median token Direct là 49, so với 63 và 60 ở hai lô Kim dùng cùng trần token. Toàn bộ 13 phán quyết U của lô few-shot được phân xử thành âm. Cần đối chứng trên cùng cặp để đo riêng tác động của few-shot.
