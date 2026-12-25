# 2026-12-15 — So sánh verifier holistic và per-condition trên CIRR val

- **Người chạy:** Phúc (Kaggle `tnina2612/cs419-cirr-condition-compare` v1)
- **Câu hỏi / giả thuyết:** Khi tách câu mô tả thành từng mệnh đề (`clause-split-v1`, [ADR 0012](../decisions/0012-clause-condition-splitter.md)) và chấm riêng từng mệnh đề, kết quả có tốt hơn verifier holistic không? Luật chọn phương pháp đã chốt trong ADR trước khi chạy.
- **Commit:** `4fec7e9` (sạch, `git_dirty: false`). Source SHA-256 `be1c490c…d6f4`.
- **Config:** `configs/shared_qwen_per_condition.yaml` (gộp điểm geomean có holistic, `soft_weight` 0,5, α = 0,8). Chỉ ghi đè runtime: `reranker.batch_size 25`.
- **Dữ liệu / split:** CIRR val, 4.181 query, gallery 2.297 ảnh. Caption lấy từ `cap.rc2.val.json` (SHA-256 `a85c3a1a…f919`). Không dùng PinPoint.
- **Phần cứng:** NVIDIA RTX PRO 6000 Blackwell, bf16, tắt Internet.
- **Chế độ model:** `fallback_mode: false`. Audit chính xác 3.536.942.080 tham số.
- **Cách so sánh:** Mọi biến thể dùng chung ứng viên Stage 1 và điểm verifier thô của một lần chạy, rồi replay bằng `src/evaluation/condition_replay.py`. Khoảng tin cậy 95% tính bằng bootstrap cặp theo query.

## Lệnh đã chạy

> Builder trong lệnh dưới đây chỉ còn trong lịch sử Git, ví dụ tại commit `e1a758c`. Runtime `kaggle/cirr_condition_compare.py` đã gỡ ngày 24/12, xem tại commit `79ea9b6`. Mã replay vẫn còn trong repo.

```powershell
py -3.14 kaggle/build_cirr_condition_compare.py
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-cirr-condition-compare" --accelerator NvidiaRtxPro6000 --timeout 32400
```

## Kết quả

Bộ tách đã tách 719/4.181 query (17,2%). 3.462 query còn lại đi đường holistic, nên ở các query này mọi biến thể đều trùng với holistic.

| Tập | Xếp hạng | mAP@10 | R@1 | R@10 | ΔAP@10 so với `holistic/fused` [CI 95%] |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Toàn bộ (4.181) | `holistic/fused` | **64,77** | 52,07 | 89,50 | |
| Toàn bộ (4.181) | `geomean+h+s0.5/fused` (luật chọn) | 64,49 | 51,66 | 89,50 | −0,27 [−0,47; −0,08] |
| Toàn bộ (4.181) | `mean+h+s0.5/fused` | 64,52 | 51,71 | 89,45 | −0,24 [−0,44; −0,05] |
| Toàn bộ (4.181) | `geomean+noh+s0.5/fused` | 64,25 | 51,45 | 89,33 | −0,51 [−0,78; −0,24] |
| Toàn bộ (4.181) | `min+h+s0.5/fused` | 63,90 | 50,90 | 89,38 | −0,87 [−1,18; −0,57] |
| Toàn bộ (4.181) | `holistic/verifier` | 62,28 | 49,17 | 88,02 | −2,49 [−3,05; −1,94] |
| Toàn bộ (4.181) | `stage1` | 61,02 | 48,43 | 87,11 | −3,74 [−4,52; −2,97] |
| Được tách (719) | `holistic/fused` | **65,60** | 52,99 | 90,26 | |
| Được tách (719) | `geomean+h+s0.5/fused` | 64,02 | 50,63 | 90,26 | −1,59 [−2,73; −0,44] |
| Được tách (719) | `mean+h+s0.5/fused` | 64,20 | 50,90 | 89,99 | −1,41 [−2,52; −0,27] |
| Được tách (719) | `geomean+noh+s0.5/verifier` | 52,73 | 39,50 | 81,78 | −12,87 [−15,15; −10,60] |
| Được tách (719) | `stage1` | 62,82 | 50,35 | 88,87 | −2,79 [−4,66; −0,92] |

Trên 719 query được tách, biến thể theo luật chọn thắng 62 query và thua 98 query. Bảng đủ 15 xếp hạng × 3 tập nằm trong `cirr_condition_compare/summary.md` và `metrics.json` của output notebook. Bản sao cục bộ nằm ở `outputs/kaggle_pinpoint/results/cs419-cirr-condition-compare-v1/`.

| Hiệu năng | Giá trị |
| :--- | ---: |
| Stage 2, query holistic (3.462): trung bình / P50 / P95 | 1.169 / 1.221 / 1.390 ms |
| Stage 2, query per-condition (719): trung bình / P50 / P95 | 3.318 / 3.297 / 4.493 ms |
| Stage 2, toàn bộ: trung bình / P50 / P95 | 1.538 / 1.249 / 3.681 ms |
| VRAM đỉnh: index / Stage 1 / Stage 2 | 8,11 / 8,10 / 9,08 GiB |
| Indexing offline | 29,2 s cho 2.297 ảnh |
| Nạp model | 756 s |
| Tổng thời gian notebook | 125,4 phút |

Holistic/fused đạt 64,77%. Benchmark ngày 12/12 cho cùng config đạt 64,79%. Chênh lệch 0,02 điểm, nhiều khả năng do bf16 và kích thước batch khác nhau.

## Nhận xét

- **Theo luật chốt trước, giữ holistic.** Biến thể `geomean+h+s0.5/fused` thấp hơn 0,27 điểm mAP@10, và cả khoảng tin cậy nằm dưới 0. Không biến thể gộp điểm nào thắng holistic.
- Chấm riêng từng mệnh đề làm verifier yếu đi rõ rệt. Nếu bỏ điểm holistic, verifier-only trên các query được tách tụt khoảng 13 điểm. Trộn với điểm holistic và Stage 1 chỉ giảm bớt thiệt hại, không đảo được kết quả.
- Một giải thích khả dĩ: reranker được huấn luyện để chấm cả câu so với ảnh. Khi cắt câu, mỗi mệnh đề mất ngữ cảnh, ví dụ "make it red" không còn chỉ rõ vật gì. Phần này chưa được kiểm chứng.
- Per-condition còn chậm gần gấp 3 lần trên các query được tách.

## Bước tiếp theo

- ADR 0012 chuyển sang "Đã quyết định: giữ holistic".
- Chạy lại PinPoint holistic ở HEAD với `configs/shared_qwen_huy_phuc.yaml` rồi chấm lượt đó, theo [runbook](../handoff/pinpoint-kaggle-runbook.md#verifier-per-condition-adr-0012).
- Lượt [PinPoint per-condition](2026-12-15-pinpoint-per-condition-full.md) chỉ là ablation, chấm sau hạn 23/12.
