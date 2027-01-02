# 2026-12-30 — Tìm lần ba, 50 + 20 + 20, V2-D + V12-D

**Trên đủ 7.635 câu PinPoint, bản có gộp đạt Overall 0,272064, tăng 0,001620 [+0,000743 đến +0,002657] so với 50 + 20.** Không gộp đạt 0,264553, tăng 0,001313 [+0,000757 đến +0,001931]. PinPoint chỉ để báo cáo (DR-02). Chưa đo Overall trên val nên chưa chọn làm bản nộp.

- **Câu hỏi:** lặp lại bước kéo vector trên 70 ảnh đã chấm để tìm thêm 20 ảnh có giúp không?
- **Commit** `2c6b361`, cây Git có thay đổi. SHA-256 mã nguồn đóng gói `aa8d4cf9103b29c4081da3ca7440d9bf5bd90e193760cb747615c9df9f564820`.
- **Cấu hình:** [V2-D](../../configs/wemm_lora_v2d.yaml) `keep_1@0.5` + [V12-D](../../configs/reranker_lora_v12d.yaml). Lượt ba dùng nguyên thông số lượt hai: 10 ảnh trộn cao nhất có p ≥ 0,5, pull 0,25. Trộn cả 90 ảnh với trọng số 0,8, cosine gốc. Không train.
- **Kaggle:** tài khoản Bảo, notebook riêng tư `cs419-third-round`, RTX PRO 6000 Blackwell Server Edition, 81,2 phút, 152.700 cặp trong 4.766,8 giây. `fallback_mode: false`, `labels_read: false`, 3.987.925.824 tham số.
- **Trạng thái xuất:** `valid_for_submission: false` cho tới khi có Overall trên val. Bản gộp còn chờ TA.

## Cơ sở chọn trên val

Khóa lúc 19:06:58, trước khi đọc nhãn PinPoint. Trên 1.403 câu, recall của nhóm ảnh tăng từ 0,8804 lên 0,8984, chênh +0,0179 [+0,0127 đến +0,0238]. Riêng 110 câu hai ảnh tăng 0,0500 [+0,0197 đến +0,0834]. Overall trên val bị bỏ qua theo yêu cầu của người dùng. Trộn 3, 5, 10 ảnh Text-only vào lượt ba làm recall giảm 0,0004, 0,0011 và 0,0058 nên không thêm.

## Kết quả trên PinPoint

Khoảng 95% dùng bootstrap theo nhóm ảnh tham chiếu, 1.000 lần, seed 42.

| Bản | Overall | mAP@1 | mAP@10 | Recall@10 | mAP@50 | Recall@50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 + 20 | 0,263241 | 0,352063 | 0,236704 | 0,292811 | 0,255195 | 0,470836 |
| 50 + 20 + 20 | 0,264553 | 0,353111 | 0,237329 | 0,292814 | 0,256881 | 0,477204 |
| 50 + 20, gộp | 0,270444 | 0,360052 | 0,246077 | 0,300033 | 0,264124 | 0,482608 |
| 50 + 20 + 20, gộp | **0,272064** | 0,361624 | 0,247244 | 0,301932 | 0,266018 | 0,487058 |

| Nhóm, có gộp | Câu | 50 + 20 | 50 + 20 + 20 | Chênh [95%] |
| :--- | ---: | ---: | ---: | :--- |
| Một ảnh | 5.641 | 0,329715 | 0,331751 | +0,002036 [+0,000811 đến +0,003403] |
| Một ảnh, ảnh dùng ở hơn 30 câu | 988 | 0,117556 | 0,118337 | +0,000782 [−0,001718 đến +0,001333] |
| Hai ảnh | 1.006 | 0,085649 | 0,085404 | −0,000244 [−0,001304 đến +0,000868] |

## Nhận xét

- Mức tăng đến từ câu một ảnh. Mức tăng recall lớn của câu hai ảnh trên val không lặp lại trên PinPoint.
- Điểm V12-D trên các cặp đã lưu lệch trung bình 0,00744.
- Chi phí chấm tăng từ 70 lên 90 ảnh mỗi câu. Không đo riêng độ trễ, RAM hay VRAM đỉnh.
- Chưa chạy unit test cho mã mới.

## Lệnh đã chạy

```powershell
.venv/Scripts/python.exe -X utf8 -B kaggle/build_third_round.py
kaggle kernels push -p outputs/third_round/bao_notebook --accelerator NvidiaRtxPro6000 -t 7200
kaggle kernels output bonguynvnl/cs419-third-round -p artifacts/kaggle/cs419-third-round/run-v1
.venv/Scripts/python.exe -X utf8 -B kaggle/score_third_round.py
```

Số liệu ở `outputs/third_round/metrics_local.json`, không đưa vào Git. Để chấm lại, dùng `outputs/third_round/pinpoint_pools_EVAL_ONLY.npz` cho 70 ảnh đầu và `outputs/third_round/candidates.npz` cho 20 ảnh mới. Thứ tự ID ảnh lấy từ `pinpoint_vectors_EVAL_ONLY/ids.json` của V2-D.

## Bước tiếp theo

Chấm khoảng 6.200 cặp còn thiếu trên val để có Overall. Chỉ dùng làm bản nộp nếu val không giảm.
