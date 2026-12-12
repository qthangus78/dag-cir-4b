# 2026-12-11 — Chấm CIRR Top 8 với ba ví dụ direct

- **Người chạy** Codex qua Kaggle `ducphuc16`.
- **Mục tiêu** Thử ba ví dụ A/B/U minh họa thay đổi phụ có thể bỏ qua, dấu hiệu vi phạm nhìn thấy và chi tiết quyết định bị che.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** 116 query CIRR train và 928 cặp 6+2, lấy từ 120 query chưa phân cho phiên nào trong kế hoạch đã khóa. Còn bốn query chưa khởi chạy.
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, cạnh ảnh tối đa 672 px và trần 900 token mỗi lượt. `direct_few_shot: true` đưa ba ví dụ dạng văn bản vào prompt direct. Lượt ID nguồn giữ prompt, ID và validator của pilot. A/B được ghi từ token đầu và dùng để xử lý đầu ra U hoặc sai định dạng.
- **Phần cứng yêu cầu** NVIDIA RTX PRO 6000, Generalist Gaming Agent, private, Internet Off, timeout 9.900 giây. Quota Phúc trước khi chạy là 2,82 giờ.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false`. Đây là lần chấm đề xuất nhãn ngoại tuyến.

## Lệnh đã chạy

```powershell
python -m unittest discover -s tests -q
python artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-few-shot/stage_few_shot.py
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-few-shot/phuc-few-shot-01 --accelerator NvidiaRtxPro6000 --timeout 9900
```

## Trạng thái

76 test đạt, 3 bỏ qua. Bộ nạp xác minh 928 `pair_id` duy nhất và 1.016 ảnh liên quan. Bộ kiểm notebook đối chiếu danh sách query với 1.080 query đã giao phiên và xác nhận prompt direct là thay đổi duy nhất trong mô-đun chấm. Kaggle trả `RUNNING` cho phiên 1 sau khi rút tiêu đề về giới hạn 50 ký tự. [Log phiên few-shot](https://www.kaggle.com/code/ducphuc16/cirr-judge-32b-top8-direct-phuc-few-shot-01/versions/1/log)

## Kết quả v1

Kaggle xác nhận `COMPLETE`. Hậu kiểm ngày 12-12 xác minh đủ 928 cặp và 116 query theo kế hoạch, checksum ZIP và manifest `complete`. GPU thực tế là RTX PRO 6000 Blackwell Server Edition. [Output v1](https://www.kaggle.com/code/ducphuc16/cirr-judge-32b-top8-direct-phuc-few-shot-01/versions/1/output) · [Đối chiếu toàn bộ cohort](2026-12-11-cirr-top8-wave2.md#đối-chiếu-đủ-1200-query)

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
