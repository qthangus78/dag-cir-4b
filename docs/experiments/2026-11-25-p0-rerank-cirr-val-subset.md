# 2026-11-25 — P0: reranker Qwen3-VL-Reranker-2B trên tập con CIRR val (299 truy vấn) + quét fusion/gate

- **Người chạy:** TODO
- **Câu hỏi / giả thuyết:**
  1. Reranker cross-encoder cải thiện bao nhiêu so với tầng 1? Mốc tầng 1 trên cả val là R@1 41,95 và R@50 95,15 (xem [baseline tầng 1](2026-11-25-p0-stage1-baseline-cirr-val.md)).
  2. Nên đặt alpha trộn điểm và các ngưỡng gate ở đâu?
- **Commit:** `720b58b`, cây bẩn. Phần chưa commit gồm `scripts/sweep_fusion.py` mới, `--shard` cho `--phase fuse` và guard DR-02 trong `scripts/run_retrieval.py`. Diagnostics ghi `git_dirty: true`.
- **Config:** `configs/p0_native_rerank.yaml`, không ghi đè. Sweep chỉ thay offline các giá trị `fusion.rerank_weight_alpha`, `fusion.tail_prior_scale`, `reranker.adaptive_gate.{margin_threshold, entropy_threshold, min_rerank_k}`.
- **Dữ liệu / split:**
  - CIRR val, tập con cố định `--shard 0/14` (mỗi truy vấn thứ 14 theo thứ tự dataset, 299/4.181 truy vấn).
  - Reranker chấm toàn bộ pool top-50 (`--score-full-pool`, 14.950 cặp), nên mọi thiết lập gate đều phát lại offline được.
  - Ảnh tham chiếu bị loại khỏi kết quả.
- **Phần cứng:** RTX 4050 Laptop 6 GB, AMD 16 luồng, Windows 11, Python 3.13.5, bf16. Reranker chạy `batch_size: 4`, `max_pixels: 262144`.
- **Chế độ model:**
  - `fallback_mode: false`, `fallback_components: []`, `dag_head_enabled: false`.
  - `valid_for_submission: false` chỉ vì đây là export tập con (`query_subset: 0/14, 299/4181`, zip `SUBSET_DO_NOT_SUBMIT`). Model thật, nên số liệu dùng được cho báo cáo.

## Lệnh đã chạy

```powershell
$env:PYTHONIOENCODING = "utf-8"
$out = "outputs/p0_cirr_val_rerank"
.\.venv\Scripts\python.exe scripts/run_retrieval.py --phase stage1 --config configs/p0_native_rerank.yaml `
  --dataset-type cirr --data-dir data/CIRR --split val --index-dir artifacts/cirr_val_index --output-dir $out --top-k 50
# Chạy 2 phiên: phiên 1 dừng sau 90 truy vấn (treo do VRAM, xem Nhận xét), phiên 2 resume từ phần đã xác nhận.
.\.venv\Scripts\python.exe scripts/run_retrieval.py --phase rerank --config configs/p0_native_rerank.yaml `
  --output-dir $out --shard 0/14 --score-full-pool
.\.venv\Scripts\python.exe scripts/run_retrieval.py --phase fuse --config configs/p0_native_rerank.yaml `
  --dataset-type cirr --data-dir data/CIRR --split val --output-dir $out --shard 0/14 --top-k 50
.\.venv\Scripts\python.exe scripts/sweep_fusion.py --config configs/p0_native_rerank.yaml --data-dir data/CIRR `
  --split val --output-dir $out --shard 0/14
```

Grid quét có 8.064 điểm:
- α ∈ {0; 0,1; …; 0,6; 0,68; 0,7; 0,8; 0,9; 1};
- tail ∈ {0; 0,35; 0,7; 1};
- margin ∈ {0; 0,015; 0,025; 0,04; 0,065; 0,1; ∞};
- entropy ∈ {3,3; 3,45; 3,6; 3,75; 3,85; ∞};
- min_k ∈ {5; 10; 15; 25}; max_k = 50.

Mục tiêu tối ưu là mAP@10. Kết quả nằm ở `$out/sweep/fusion_sweep.csv` và `fusion_sweep_summary.json`.

## Kết quả

Kết quả chính thức của config P0 trên 299 truy vấn, từ `--phase fuse`, `pipeline_diagnostics.json`:

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0.5719 | 0.6747 | 0.6813 | 0.6845 | 0.6850 |
| Recall | 0.5719 | 0.8328 | 0.8796 | 0.9231 | 0.9431 |

Chẩn đoán:
- mAP@10 không tính hard negative: 0.7141 (ΔmAP 4,82%). Tầng 1 trên cả val là 6,52%.
- NegRecall@10: 0.2990. Tầng 1 trên cả val là 0.2600, nhưng đó là tập khác, chưa so trực tiếp được.

So sánh trên cùng 299 truy vấn (sweep, `fuse_record` giống hệt `--phase fuse`; dòng config khớp đúng kết quả ở trên):

| Cấu hình | α | tail | margin | entropy | min_k | Rerank TB (ứng viên) | R@1 | R@5 | R@10 | R@25 | R@50 | mAP@10 | mAP@50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chỉ tầng 1 | — | — | — | — | — | 0 | 44,82 | 74,25 | 81,94 | 91,97 | 94,31 | 0,5683 | 0,5753 |
| Config P0 (gate mặc định) | 0,68 | 0,35 | 0,065 | 3,45 | 15 | 47,0 | 57,19 | 83,28 | 87,96 | 92,31 | 94,31 | 0,6813 | 0,6850 |
| Tốt nhất in-sample | 0,8 | 0,7 | 0,015 | 3,3 | 5 | 45,8 | 59,87 | 83,28 | 89,30 | 92,31 | 94,31 | 0,6985 | 0,7009 |
| Pareto #1 | 0,8 | 0 | 0 | ∞ | 5 | 8,6 | 55,52 | 74,92 | 82,27 | 91,97 | 94,31 | 0,6455 | 0,6523 |
| Pareto #2 | 0,8 | 0 | 0,015 | ∞ | 5 | 12,4 | 57,19 | 77,93 | 84,95 | 92,98 | 94,31 | 0,6664 | 0,6718 |
| Pareto #3 | 0,8 | 0,7 | 0,015 | ∞ | 10 | 16,6 | 57,86 | 82,27 | 86,96 | 92,98 | 94,31 | 0,6772 | 0,6809 |
| Pareto #4 | 0,8 | 0 | 0 | 3,85 | 5 | 17,8 | 58,53 | 80,27 | 87,29 | 92,64 | 94,31 | 0,6823 | 0,6861 |
| **Pareto #5** | **0,8** | **0** | **0,015** | **∞** | **15** | **20,7** | **59,53** | **83,95** | **87,96** | **92,98** | **94,31** | **0,6936** | **0,6967** |
| Pareto #6 | 0,8 | 0 | 0 | 3,85 | 15 | 24,9 | 59,53 | 83,95 | 88,63 | 92,64 | 94,31 | 0,6944 | 0,6971 |
| Pareto #7 | 0,8 | 0 | 0,015 | ∞ | 25 | 29,1 | 59,53 | 83,95 | 89,30 | 92,98 | 94,31 | 0,6964 | 0,6991 |
| Pareto #8 | 0,8 | 0 | 0,04 | 3,75 | 5 | 35,7 | 59,53 | 83,95 | 89,30 | 92,31 | 94,31 | 0,6968 | 0,6991 |

Pareto: không cấu hình nào rẻ hơn (rerank ít ứng viên hơn) mà có mAP@10 cao hơn. Hai hàng cuối của đường Pareto (45,6–45,8 ứng viên, mAP@10 0,698) không ghi lại ở đây.

Độ bất định:
- **Config P0 so với tầng 1:** ΔmAP@10 = 0,1130, bootstrap 95% CI [0,0788; 0,1474]. R@1: 52 truy vấn lên hạng 1, 15 truy vấn mất hạng 1.
- **Tốt nhất in-sample so với tầng 1:** ΔmAP@10 = 0,1302, CI [0,0909; 0,1689]. R@1: được 62, mất 17.
- **2-fold** (chọn trên một nửa, đo trên nửa kia): mAP@10 held-out trung bình 0,6872, so với in-sample 0,6985 (độ lạc quan khoảng 0,011).
  - Nửa 1 chọn α=0,9, tail=0, margin=0,015, entropy=∞, min_k=25: held-out 0,7160, tầng 1 trên cùng nửa 0,6178.
  - Nửa 2 chọn α=0,8, tail=0,7, margin=0,015, entropy=3,3, min_k=5: held-out 0,6584, tầng 1 trên cùng nửa 0,5191.

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 2.555.148.545 (BGE-VL-large 427.616.513 + Qwen3-VL-Reranker-2B 2.127.532.032; `exact_pytorch`, audit `compliant: true`) |
| Độ trễ trung bình / truy vấn, config P0 (47,0 ứng viên) | 15.484 ms (trung vị 13.042 ms) |
| Độ trễ P95 / truy vấn, config P0 | 24.250 ms. Riêng phiên 2, không bị nhiễu, 50 ứng viên: TB 13.908 ms, trung vị 12.972 ms, P95 19.210 ms |
| Reranker / ứng viên | trung vị 260,4 ms, TB 329,4 ms (14.950 cặp) |
| Độ trễ ước tính, Pareto #5 (20,7 ứng viên) | 7.081 ms |
| Tầng 1 / truy vấn (cả val) | TB 160,5 ms, P95 238,6 ms |
| RAM / VRAM đỉnh | 2.392 MB / 4.488 MB (phiên reranker). Tầng 1: 1.567 MB / 842 MB |
| Thời gian indexing offline | 31,42 s (2.297 ảnh, 73,1 ảnh/s), riêng khỏi độ trễ truy vấn |

## Nhận xét

- **Reranker có ích rõ rệt, kể cả khi chưa tune.**
  - R@1 tăng từ 44,82 lên 57,19 (+12,4 điểm), R@10 từ 81,94 lên 87,96, mAP@10 từ 0,568 lên 0,681. CI của mức tăng mAP@10 là [0,079; 0,147], không chứa 0.
  - Có 52 truy vấn lên hạng 1 và 15 truy vấn mất hạng 1.
  - ΔmAP giảm từ 6,52% xuống 4,82%: reranker bớt bị hard negative cùng `img_set` lừa.
  - R@50 không đổi (94,31), đúng như kỳ vọng vì reranker chỉ sắp xếp lại pool.
- **Gate mặc định gần như không cắt được gì.**
  - Trung bình vẫn rerank 47,0/50 ứng viên. Chỉ 26/299 truy vấn (8,7%) đi đường nhanh; còn lại 200 do margin thấp, 49 do entropy cao, 24 do có phủ định.
  - Entropy softmax top-50 (T = 0,07) có trung vị 3,74 trên CIRR val, cao hơn ngưỡng 3,45; mức tối đa là ln 50 = 3,91.
  - Vì vậy chú thích "cuts average latency by ~55%" trong config **không đúng trên CIRR**.
- **α nên khoảng 0,8–0,9.** Mọi điểm trên đường Pareto đều có α = 0,8, và cả hai fold đều chọn α 0,8–0,9. α = 0,68 thì tin tầng 1 quá nhiều.
- **Không cần tiêu chí entropy; tiêu chí margin là đủ.**
  - **Pareto #5** dùng α 0,8, tail 0, margin 0,015, bỏ entropy, min_k 15. Nó rerank trung bình 20,7 ứng viên, ít hơn một nửa so với P0.
  - mAP@10 đạt 0,6936, cao hơn P0 (0,6813) và chỉ kém mức tốt nhất 0,005. R@1 đạt 59,53. Độ trễ ước tính khoảng 7,1 s thay vì 15,5 s.
  - Margin 0,015 xuất hiện ở cả hai fold; entropy và tail thì không ổn định giữa hai fold.
- **Nhiễu:** với 299 truy vấn, mỗi truy vấn bằng 0,33 điểm R@1. Chênh lệch giữa các hàng Pareto từ #5 trở đi (≤ 0,005 mAP@10) nằm trong nhiễu. Hàng tốt nhất in-sample lạc quan khoảng 0,011 so với 2-fold.
- **Độ trễ vẫn là vấn đề lớn nhất.** Khoảng 0,26 s/ứng viên trên laptop, nên rerank 20 ứng viên vẫn mất khoảng 7 s/truy vấn, so với 0,16 s của tầng 1. Hiệu năng là 60% điểm (gồm cả hiệu quả tính toán), nên cần cân nhắc rerank ít ứng viên hơn, ví dụ Pareto #2–#4 với 12–18 ứng viên.
- **Sự cố khi đo:**
  - Phiên 1: truy vấn 40–45 và 60–64 chậm tới khoảng 100 s/truy vấn, do chạy unit test và `run_demo_check.py` trong `.venv` song song chiếm VRAM.
  - Sau truy vấn 90, tiến trình treo khoảng 25 phút. Nguyên nhân: `dwm` (1,6 GB) + Chrome + VS Code + reranker vượt 6 GB VRAM. Đóng Chrome thì phiên 2 chạy ổn định khoảng 13 s/truy vấn.
  - Hệ quả: TB và P95 độ trễ của config P0 bị thổi phồng bởi khoảng 11 truy vấn phiên 1. Nên báo cáo số của phiên 2.
  - Khi đo latency để báo cáo, phải chạy GPU riêng, không mở app đồ họa.

## Bước tiếp theo

1. **Đã làm:** xem [2026-11-25-p1-heldout-shard7.md](2026-11-25-p1-heldout-shard7.md). Trên shard 7/14, P1 có độ chính xác ngang P0 trong mức nhiễu (−0,0085 mAP@10, CI chứa 0), độ trễ trung bình bằng một nửa. Mức tăng in-sample không lặp lại. **Kiểm chứng trên truy vấn chưa thấy.** Pareto #5 được chọn trên chính 299 truy vấn này. Cần tạo config mới (ví dụ `configs/p1_rerank_gate_margin.yaml`: α 0,8, tail 0, margin 0,015, entropy `.inf`, min_k 15), rồi chạy `--phase rerank --shard 7/14` (không dùng `--score-full-pool`, chỉ chấm theo gate) và `--phase fuse --shard 7/14` trên một shard khác. Ước tính khoảng 27 phút trên laptop. So với P0 trên cùng shard.
2. Sửa chú thích "~55%" của gate trong `configs/default_4b_pipeline.yaml` theo số đo thật (8,7% truy vấn đi đường nhanh).
3. Muốn có cả val: chạy các shard 1/14 → 13/14 trên Kaggle. Điểm của shard 0/14 được giữ lại.
4. Hai hạng mục compliance còn mở, ghi lại từ lần review:
   - `--final-pinpoint-eval` trong `--phase fuse` có thể biến thành vòng tune trên PinPoint nếu thiếu kỷ luật. Đề xuất: khóa cờ này theo config của lần nộp cuối.
   - Audit trong fuse chỉ lấy `audit_components` từ meta của shard đầu tiên.
