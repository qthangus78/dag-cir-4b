# 14–15/12/2026 — Shared Qwen chấm toàn câu và từng mệnh đề

**Giữ cách chấm toàn câu (holistic)** theo [ADR 0012](../decisions/0012-clause-condition-splitter.md). Trên CIRR val, tách mệnh đề giảm mAP@10 0,27 điểm phần trăm và tăng thời gian chấm. Trên PinPoint, lượt tách mệnh đề chỉ đo hiệu năng và số câu được tách. [Lượt toàn câu](#chấm-toàn-câu-trên-pinpoint) có điểm riêng.

Phúc chạy trên RTX PRO 6000 Blackwell, BF16, batch rerank 25, tắt Internet. Shared Qwen có 3.536.942.080 tham số, `fallback_mode: false`. Hai notebook tách mệnh đề ngày 15/12 dùng commit sạch `4fec7e9` và `configs/shared_qwen_per_condition.yaml`.

## CIRR val

`clause-split-v1` tách 719/4.181 câu. Các biến thể dùng cùng điểm toàn câu cho 3.462 câu còn lại. `src/evaluation/condition_replay.py` dùng chung ứng viên Stage 1 và điểm verifier thô. Quy tắc định trước kết hợp trung bình nhân với điểm toàn câu, `soft_weight=0,5` và α = 0,8.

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

Điểm tính theo phần trăm. Chênh lệch và khoảng tin cậy 95% tính bằng bootstrap ghép cặp theo truy vấn trước khi làm tròn. Trong 719 câu được tách, chấm theo mệnh đề thắng 62 và thua 98. Stage 2 mất trung bình 3.318 ms/câu được tách và 1.169 ms/câu còn lại, VRAM đỉnh 9,08 GiB. Dựng index 2.297 ảnh mất riêng 29,2 giây.

Notebook `tnina2612/cs419-cirr-condition-compare` v1 lưu đủ 15 cách xếp hạng trong `cirr_condition_compare/summary.md` và `metrics.json`. Cần dùng builder lịch sử tại `e1a758c` và runtime tại `79ea9b6` nếu tái lập từ mã đã gỡ.

```powershell
py -3.14 kaggle/build_cirr_condition_compare.py
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-cirr-condition-compare" --accelerator NvidiaRtxPro6000 --timeout 32400
```

## PinPoint

### Chấm từng mệnh đề

Trên bản `059d6e4`, 1.094/7.635 truy vấn (14,3%) được tách thành mệnh đề. 6.541 truy vấn còn lại vẫn chấm toàn câu. P95 của Stage 2 trên toàn tập tăng từ **1,98 giây** ở [lượt holistic](#chấm-toàn-câu-trên-pinpoint) lên **3,55 giây**. Trung bình là 1.690 ms/truy vấn, VRAM đỉnh 10.690 MB. Lập index riêng cho 109.598 ảnh mất 1.087 giây.

Notebook `tnina2612/cs419-pinpoint-per-condition` v1 lưu `stage2.jsonl` kèm `verifier_detail`, SHA-256 `ee847c64…0599`. Lượt này có `complete: true`, `labels_scored: false` và `valid_for_submission: false`. YAML đã gỡ ngày 24/12. Để chấm lại bằng đúng mã và YAML, tạo cây làm việc riêng bằng `git worktree add ../cs419-per-condition 4fec7e9`. Trong cây đó, truyền đường dẫn tuyệt đối cho `--run-dir` và `--data-dir` khi gọi `scripts/score_pinpoint.py`.

```powershell
py -3.14 kaggle/build_pinpoint_shared_qwen.py --config configs/shared_qwen_per_condition.yaml --slug cs419-pinpoint-per-condition
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-per-condition" --accelerator NvidiaRtxPro6000 --timeout 32400
```

### Chấm toàn câu trên PinPoint

Hai lượt dùng [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml) với `reranker.batch_size=25` cho **cùng thứ tự top 50 ở cả 7.635 câu**. Nhóm chọn phương pháp trên [CIRR val](#cirr-val) và chấm bản trộn ngày 15/12, **Overall 0,2360**.

- PinPoint `059d6e4` có 1.006 truy vấn hai ảnh. Nhóm lập index cho 109.598/109.600 ảnh vì hai ảnh CDN trả HTTP 403. Cả 7.635 truy vấn đều đi qua `gate_disabled:holistic`.
- Cả hai notebook suy luận trước khi đọc nhãn, `complete: true`, `labels_scored: false`, `valid_for_submission: false`. Nhóm chấm điểm cục bộ.

#### Lượt đầu ngày 14/12

Tại commit sạch `33bf254`, lượt thử 20 truy vấn dựng index FAISS FlatIP trong 1.090 giây, VRAM đỉnh 8,2 GiB. Lượt đầy đủ dùng lại index này. Stage 2 mất trung bình 1.397 ms/truy vấn, P95 là 1.982 ms. Notebook `tnina2612/cs419-pinpoint-shared-qwen` v1 ghi `stage2_sha256` là `62df69b4…f5d2`.

```powershell
py -3.14 kaggle/build_pinpoint_shared_qwen.py --slug cs419-pinpoint-shared-qwen-smoke --query-limit 20
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen-smoke" --accelerator NvidiaRtxPro6000 --timeout 32400
py -3.14 kaggle/build_pinpoint_shared_qwen.py --resume-from tnina2612/cs419-pinpoint-shared-qwen-smoke
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen" --accelerator NvidiaRtxPro6000 --timeout 32400
```

#### Lượt chấm ngày 15/12

Mã khóa ở lượt đầu chưa đọc lịch sử Git. Nhóm chạy lại từ commit sạch `f996af0` và dựng lại index. Notebook `tnina2612/cs419-pinpoint-holistic-head` v1 ghi `stage2_sha256` là `90173ce9…`. Cả hai lượt đều qua `check_run`.

```powershell
py -3.14 kaggle/build_pinpoint_shared_qwen.py --config configs/shared_qwen_huy_phuc.yaml --slug cs419-pinpoint-holistic-head
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-holistic-head" --accelerator NvidiaRtxPro6000 --timeout 32400
```

| Hiệu năng | Giá trị |
| :--- | ---: |
| Indexing offline | 1.090 s cho 109.598 ảnh |
| Encode query | 93 s (82,3 query/s, batch 32), VRAM đỉnh 9,8 GiB |
| Tìm kiếm Stage 1 | 203 s cho 7.635 query |
| Verifier và trộn điểm, trung bình / P50 / P95 | 1.396 / 1.334 / 1.981 ms mỗi query |
| VRAM đỉnh Stage 2 | 10.690 MB |
| Nạp model và audit | 673 s |
| Tổng thời gian notebook | 212,1 phút |

#### Điểm PinPoint

Ngày 15/12, nhóm chấm bản trộn bằng `scripts/score_pinpoint.py --config configs/shared_qwen_huy_phuc.yaml`. Nhật ký ghi nhận một lần chấm cho phương pháp này trước hạn 23/12. `final_pinpoint_eval_lock.json` lưu mã `cd1de76f590ff8b5`. Điểm tính theo phần trăm.

| Metric | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP@K | 32,22 | 23,01 | **20,93** | 21,49 | 22,15 |
| Recall@K | 5,65 | 18,27 | 26,72 | 36,49 | 41,26 |
| HitRate@K | 32,22 | 53,60 | 61,40 | 68,77 | 72,57 |

Khi bỏ âm khó, mAP@10 đạt 0,2216 (ΔmAP 5,91%). NegRecall@10 là 0,0919 và Ling. Sens. là 0,1975. Nhóm không dùng các điểm này để tinh chỉnh tham số (DR-02).
