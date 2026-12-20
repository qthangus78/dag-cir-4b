# 19/12/2026 — PinPoint với Huy A9 và LoRA V7

- **Phiên chạy:** Codex theo yêu cầu của nhóm, trên tài khoản Bảo. [Kaggle phiên 1](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-a9-lora-v7/versions/1/log) đã được nhận và đang `QUEUED` ở lần kiểm tra. [Notebook CPU chuẩn bị checkpoint A9](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-a9-inputs/versions/1) đã `COMPLETE`.
- **Mã:** Base `e304544`, cây Git có thay đổi, code Huy `87c78ad503a09ed7ecb7745a816cd707a563f754`. Mã nhúng SHA-256 `e005d511344cd553c2231120a8db1c14fe8625e390e2f8ff3aef30dcfcb5aff9`. SHA-256 notebook cục bộ `e7322d80b9cc91fa5aeccd46a917307c738e8d0ed82996672036eadf88eab995`. Đã tải lại và đối chiếu năm cell cùng tám nguồn đầu vào.
- **Cấu hình:** [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), query adapter A9 E4/E2 [từ release của Huy](https://github.com/qthangus78/dag-cir-4b/releases/tag/huy-cirr-20261218), verifier V7 bước 936, hệ số trộn 0,8. Hai adapter được đối chiếu SHA-256 với manifest release. PinPoint `059d6e4`, đủ 7.635 câu theo kế hoạch. Dùng index ảnh Qwen gốc và tính Stage 1 mới. Cache `p_yes` của [hai shard V7](2026-12-19-pinpoint-lora-v7.md) chỉ dùng cho cặp truy vấn–ảnh trùng ID. Chi tiết ở [ADR 0017](../decisions/0017-huy-a9-lora-v7-cache.md).
- **Phần cứng yêu cầu:** RTX PRO 6000 BF16, batch mã hóa query 16, nhóm rerank 4 câu, Internet tắt. Dừng mềm ở 20.400 giây, timeout 21.600 giây. Tham số dự kiến 3.560.797.184. Kiểm kê thực tế và cờ fallback được xác minh khi nạp model. Xuất nghiên cứu với `valid_for_submission: false`.

## Lệnh đã chạy

```powershell
kaggle -W kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-a9-inputs --timeout 1800
python -B kaggle/build_pinpoint_a9_v7.py
kaggle -W kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-a9-lora-v7 --accelerator NvidiaRtxPro6000 --timeout 21600
kaggle -W kernels status bonguynvnl/cs419-pinpoint-a9-lora-v7
```

## Kết quả

Kiểm tra cục bộ xác minh SHA-256 hai shard, 7.635 ID và 381.750 xác suất lịch sử. Hai bài kiểm thử cache và toàn bộ bộ 189 unittest đều đạt. Chi phí lập index offline thuộc lượt V5.

## Tiếp tục từ Quick Save v2

- [Quick Save v2](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-a9-lora-v7/versions/2) lưu đủ 7.635 dòng Stage 1 và 5.180 dòng Stage 2. `run.json` vẫn ghi `count: 0` vì notebook chưa chạy đến bước tổng kết. Số 5.180 được xác minh từ từng dòng Stage 2, từ `query_00001` đến `query_05330` theo thứ tự trong Stage 1.
- Trong phần đã lưu, V7 dùng lại 146.429 điểm và chấm mới 112.571 cặp. 2.455 câu còn lại chứa 70.391 cặp đã có điểm V7 và 52.359 cặp cần chấm mới. Kiểm kê gốc ghi 3.560.797.184 tham số và `fallback_mode: false`.
- Stage 1 thực đo gồm 358,898 giây mã hóa query và 400,508 giây tìm ứng viên. Notebook nạp lại index V5 trong 6,957 giây. Tổng độ trễ rerank và fusion đã ghi cho 5.180 dòng là 3.363,125 giây. RAM và VRAM đỉnh phần này chưa được lưu trong Quick Save.
- [Phiên tiếp tục v1](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-a9-lora-v7-resume/versions/1/log) được đẩy lên tài khoản Bảo, RTX PRO 6000 BF16, Internet tắt. Commit `e304544`, cây Git có thay đổi, mã nhúng SHA-256 `4a1162e447bb7a24a5704377cbe434aafe75f0ccb6c3f3a33af30ed04fd40cf5`. Giữ checkpoint E4/E2, V7 bước 936, fusion và tập 7.635 câu. Lượt này kiểm tra lại xếp hạng đã lưu và tiếp tục từ `query_05331`. Kiểm tra cục bộ trên đúng artifact và 189 unittest đều đạt.

```powershell
kaggle -W kernels output bonguynvnl/cs419-pinpoint-a9-lora-v7/2 -p outputs/kaggle_pinpoint/results/bao-a9-v7-quicksave-v2 --page-size 100
python -B kaggle/build_pinpoint_a9_v7.py --resume-from outputs/kaggle_pinpoint/results/bao-a9-v7-quicksave-v2/pinpoint_a9_v7
kaggle -W kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-a9-lora-v7-resume --accelerator NvidiaRtxPro6000 --timeout 21600
```

## Điểm toàn bộ 7.635 câu

Đã tải [điểm JSON](../../outputs/kaggle_pinpoint/results/bao-a9-v7-full-7635/pinpoint_a9_v7/pinpoint_metrics.json) và [manifest](../../outputs/kaggle_pinpoint/results/bao-a9-v7-full-7635/pinpoint_a9_v7/run.json) của phiên tiếp tục. Manifest ghi `complete: true`, `labels_scored: true`, `fallback_mode: false` và `valid_for_submission: false` cho lượt nghiên cứu trên cây mã có thay đổi. Stage 2 SHA-256 theo manifest là `a3e373433ad9f325d23351760992620f02aa486b2db35baf558bb7e0709aae3e`. Trên toàn bộ lượt, 216.820 cặp dùng lại điểm V7 và 164.930 cặp được GPU chấm mới.

```powershell
kaggle -W kernels output bonguynvnl/cs419-pinpoint-a9-lora-v7-resume/1 -p outputs/kaggle_pinpoint/results/bao-a9-v7-full-7635 --file-pattern '(run\.json|pinpoint_metrics\.json)$' --page-size 100
```

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,282384 | 0,194306 | 0,174556 | 0,180592 | 0,188406 |
| Recall | 0,046864 | 0,159265 | 0,231944 | 0,326465 | 0,385257 |
| HitRate | 0,28238 | 0,51198 | 0,58638 | 0,66392 | 0,71081 |

- Overall đạt **0,206184**. mAP@10 khi bỏ hard negative là 0,17834 (ΔmAP 2,166%). NegRecall@10 là 0,05164. Ling. Sens. là 0,21477.
- [Shared Qwen gốc](2026-12-15-pinpoint-holistic-head.md) đạt Overall 0,2360 trên cùng bản phát hành và số câu. [Qwen embedding gốc với cùng LoRA V7](2026-12-19-pinpoint-lora-v7.md#kết-quả-v7-trên-đủ-7635-câu) đạt 0,229964. So với lượt giữ cùng adapter V7, khi dùng Stage 1 A9, mAP@10 giảm 2,60 điểm phần trăm và Recall@50 giảm 2,73 điểm phần trăm. Reranker chỉ sắp lại 50 ứng viên, nên Recall@50 phản ánh độ bao phủ của Stage 1.
- Phiên tiếp tục mất 1.801,782 giây. Trên 2.455 câu mới, rerank và trộn điểm trung bình 711,837 ms/câu, P95 1.170,303 ms, RAM đỉnh 3.927,59 MB, VRAM đỉnh 9.762,78 MB, 0 OOM. Tính cả 5.180 câu từ Quick Save, trung bình khoảng 669 ms/câu, ước tính từ tổng độ trễ của Quick Save và trung bình đã làm tròn của lượt tiếp tục. P95 và bộ nhớ đỉnh cho toàn bộ hai lượt chưa được xác minh.
