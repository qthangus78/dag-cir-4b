# 2026-12-30 — V2-D + V12-D 50 + 20 trên đủ 7.635 câu PinPoint

**Gộp tăng Overall từ 0,263241 lên 0,270444**, chủ yếu ở câu một ảnh. Nhóm hai ảnh giảm nhẹ. So với WeMM + V10, 50 + 20 tăng với khoảng 95% không chứa 0. Kết quả PinPoint chỉ để báo cáo (DR-02).

- Thắng dùng tài khoản Bảo chạy [phần 1](https://www.kaggle.com/code/bonguynvnl/cs419-full-rounds-1) và [phần 2](https://www.kaggle.com/code/bonguynvnl/cs419-full-rounds-2), ghép và chấm cục bộ. Phần 1 dùng lượt chạy lại sau khi hủy lượt đầu.

- **Commit** `2c6b361`, cây Git có thay đổi. SHA-256 mã nguồn đóng gói `bb34ff5340c482eddfb25a11994324e0584831ec6da2ac7f2532436332559f5c`.
- [V2-D](../../configs/wemm_lora_v2d.yaml) `keep_1@0.5` + [V12-D](../../configs/reranker_lora_v12d.yaml), 50 + 20, pull 0,25, cosine trước khi dịch vector.
- Không chạy val. Kaggle ghi `fallback_mode: false`, `labels_read: false`. Cả hai bản có `valid_for_submission: false`.

## Nguồn xếp hạng

Ghép các phần cùng cấu hình 50 + 20, không đọc nhãn.

| Nguồn | Câu |
| :--- | ---: |
| Mẫu 1.000 câu, [1.005 câu trọn cụm](#thử-nghiệm-trên-196-cụm) và 988 câu dùng chung ảnh, sau khi loại trùng | 2.720 |
| Phần 1 | 2.457 |
| Phần 2 | 2.458 |

- Với các câu cùng bộ ảnh theo cùng thứ tự, cộng `w / (60 + hạng)`, với `w` là Jaccard top 50. Giữ nguyên 988 câu có ảnh dùng ở hơn 30 câu.
- Sau khi tách `outputs/full_rounds/clusters/` và `outputs/full_rounds/shared/`, cả hai bản khớp thứ tự top 50 ở 7.635/7.635 câu.

## Kết quả

Khoảng 95% dùng bootstrap ghép cặp theo bộ ảnh, 1.000 lần, seed 42, so với bản 50 + 20, chưa hiệu chỉnh cho nhiều phép so sánh.

| Bản | Overall | Chênh [95%] | mAP@10 | Recall@10 | mAP@50 | Recall@50 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| WeMM + V10 | 0,258488 | −0,004752 [−0,006864 đến −0,002996] | 0,231770 | 0,287589 | 0,249258 | 0,464060 |
| V2-D + V12-D 50 + 20 | 0,263241 | — | 0,236704 | 0,292811 | 0,255195 | 0,470836 |
| Thêm gộp | 0,270444 | +0,007204 [+0,004408 đến +0,010176] | 0,246077 | 0,300033 | 0,264124 | 0,482608 |

### Overall theo nhóm

| Nhóm | Câu | WeMM + V10 | 50 + 20 | Thêm gộp | Khương |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Một ảnh | 5.641 | 0,3143 | 0,3197 | 0,3297 | — |
| Hai ảnh | 1.006 | 0,0839 | 0,0873 | 0,0856 | — |
| Một ảnh, ảnh dùng ở hơn 30 câu | 988 | 0,1147 | 0,1176 | 0,1176 | — |
| Swap | 3398 | 0,3143 | 0,3194 | 0,3265 | 0,3373 |
| Context Fit | 2520 | 0,2666 | 0,2701 | 0,2782 | 0,2987 |
| Composition | 894 | 0,0838 | 0,0886 | 0,0924 | 0,0963 |
| Negation | 328 | 0,2038 | 0,2129 | 0,2220 | 0,1993 |
| Complement | 307 | 0,1926 | 0,1936 | 0,2030 | 0,2087 |
| Explore | 188 | 0,1657 | 0,1787 | 0,1864 | 0,2249 |

Số của Khương lấy từ ảnh chụp, chưa kiểm chứng cấu hình. Điểm tổng ước tính bằng trung bình 6 loại.

## Kiểm tra và hiệu năng

- 40 câu đối chứng ở mỗi phần: top 10 trùng 99,75% với lượt 50 + 20 cũ. Điểm V12-D lệch trung bình 0,00554.
- Mọi câu có đúng 50 ảnh khác nhau, có trong kho và không trùng ảnh tham chiếu.
- RTX PRO 6000 Blackwell Server Edition. Phần 1: 171.993 cặp mới, 4.027,5 giây. Phần 2: 172.063 cặp mới, 4.049,9 giây. [Ngân sách suy luận](../decisions/0037-wemm-v2d-v12d.md#hệ-quả) là 3.987.925.824 tham số.
- Không đo riêng độ trễ trung bình, P95, RAM, VRAM đỉnh hay thời gian dựng index.
- `outputs/full_rounds/plain/` và `outputs/full_rounds/vote_NEEDS_TA/` chỉ giữ ZIP có hậu tố `PENDING_REVIEW_DO_NOT_SUBMIT.zip`.

## Lệnh đã chạy

```powershell
.venv/Scripts/python.exe -X utf8 -B kaggle/build_pinpoint_reference.py --full1   # và --full2
kaggle kernels output bonguynvnl/cs419-full-rounds-1 -p outputs/full_rounds --file-pattern '^full_rounds_part1.*[.](json|jsonl|npz)$'   # và -2
.venv/Scripts/python.exe -X utf8 -B kaggle/join_full_rounds.py
.venv/Scripts/python.exe -X utf8 -B kaggle/score_full_rounds.py
```

## Thử nghiệm trên 196 cụm

Trước khi đọc nhãn, nhóm khóa quy tắc gộp và chọn ngẫu nhiên trọn cụm cùng bộ ảnh theo cùng thứ tự (seed 42), bỏ 988 câu có ảnh dùng hơn 30 lần. Mẫu gồm 650 câu một ảnh (127 cụm) và 355 câu hai ảnh (69 cụm). Tỷ lệ câu hai ảnh cao hơn thực tế nên không so trực tiếp với mẫu 1.000 câu cũ.

**Trên 1.005 câu**, gộp tăng Overall ở nhóm một ảnh +0,009758 [+0,004617 đến +0,015177]. Nhóm hai ảnh gần như giữ nguyên (−0,000010). Khoảng 95% dùng bootstrap ghép cặp theo cụm 2.000 lần, seed 42, chưa hiệu chỉnh đa so sánh. Khi báo cáo đủ tập, dùng [điểm đo trực tiếp](#kết-quả).

| Bản | Overall | Chênh so với gốc [95%] | Một ảnh | Hai ảnh |
| :--- | ---: | :--- | ---: | ---: |
| Gốc 50 + 20 | 0,237935 | — | 0,309742 | 0,106176 |
| Gốc + gộp | 0,244363 | +0,006428 [+0,002344 đến +0,010472] | 0,319500 | 0,106167 |
| WeMM + V10 | 0,231689 | −0,006246 [−0,012681 đến −0,000989] | 0,302159 | 0,102640 |
| WeMM + V10 + gộp | 0,239507 | +0,001573 [−0,006822 đến +0,008744] | 0,313713 | 0,103617 |

mAP@10 tăng từ 0,210424 lên 0,219634 và Recall@10 từ 0,254056 lên 0,261295. Hai dòng WeMM + V10 dùng kết quả đối chứng đã khớp lần đo trước ở 7.635/7.635 câu.

<details>
<summary>Nguồn cache, kiểm tra và lệnh chấm 1.005 câu</summary>

- Thắng dùng [notebook phiên 1](https://www.kaggle.com/code/bonguynvnl/cs419-cluster-rounds) trên tài khoản Bảo và chấm cục bộ. Cùng cấu hình 50 + 20 và commit `2c6b361` có thay đổi. SHA-256 nguồn `f5212690d9c1e92c6e32102074096595f318175646300dd03ad7a6671c41fedb`.
- Không chạy val. Lượt này có `fallback_mode: false`, `labels_read: false`, `valid_for_submission: false`.
- Truy hồi trên RTX PRO 6000 Blackwell Server Edition mất 1.784,4 giây cho 59.788 cặp mới.
- Trong 151 câu trùng mẫu cũ, 45 bảng xếp hạng giống hệt, top 10 trùng 99,54%, Overall 0,258404 → 0,258550, chênh +0,000146 [−0,000206 đến +0,000631]. 255 cặp V12-D chấm lại lệch trung bình 0,00732, lớn nhất 0,04664.
- SHA-256 của `outputs/full_rounds/clusters/rounds_DO_NOT_SUBMIT.json` sau khi tách cache là `bfb0fdefcc4f509220e9c7a54f971741be1734e465602a5428b402e78a16ac64`.

```powershell
.venv/Scripts/python.exe -X utf8 -B kaggle/score_cluster_rounds.py
```

Mục `all` trong `outputs/full_rounds/clusters/metrics_local.json` chứa `base` và `base+vote` trên 1.005 câu. Xem [cách dựng lại cache](../../README.md).

</details>

## Điều kiện nộp bài

[ADR 0038](../decisions/0038-second-round-v12d.md) chọn một lượt 80 ảnh. Nếu chuyển sang 50 + 20, cần cập nhật ADR 0038. Gộp dùng các câu test khác để xếp hạng từng câu và [giảm 0,031317 trên val](2026-12-30-pinpoint-input-groups.md). Cần TA xác nhận trước khi dùng.
