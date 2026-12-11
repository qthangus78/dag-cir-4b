# 2026-12-11 — A0 + verifier holistic, chấm đủ pool trên CIRR tune 100 (Job 2, RTX PRO 6000)

- **Người chạy:** Phúc (kernel `tnina2612/cs419-verifier-rtx`, version 3), Claude Code thực hiện thao tác
- **Câu hỏi / giả thuyết:** Trên shortlist A0 (BGE-VL gốc, top-50), reranker holistic cải thiện thứ hạng so với stage 1 bao nhiêu? Lượt này cũng tạo cache điểm đầy đủ đầu tiên. Khoa dùng nó để replay các độ sâu rerank, và nó là mốc cho Job 3 (holistic so với per-condition).
- **Commit:** `9e03a43` (**bẩn**: nhánh `phuc/verifier-per-condition` chưa commit).
  - Code chạy trên Kaggle là dataset `tnina2612/cs419-cir-code`, bản trước khi sửa bộ đếm fallback. Vì vậy `session_stats_this_run.fallback_queries` ghi 100, dù thực tế không có query nào fallback (xem log Job 1).
  - Phần chấm điểm không bị ảnh hưởng.
- **Config:** `configs/verifier_per_condition.yaml` (bf16), `config_id` `35d250a942ca279d`. Không ghi đè. Tham số job: `--scoring holistic`
- **Dữ liệu / split:**
  - CIRR val (mirror `anhngzv/cirr-cir`), gallery 2.297 ảnh.
  - Tune gồm 100 query, sinh bằng `make_cirr_holdout.py` (seed 42), giống hệt Job 1.
  - Pool `a0_a0_cirrtune100_rtx`, shortlist sha256 `35e66df96e41fc43d3393dfb471b3f8b9b25f71dcd4d704ec4982d6c45fa720a`.
  - Nhãn: qrels CIRR (`target_hard`). Ảnh gần đúng là các thành viên khác của `img_set`.
  - Mẫu số AP: `min_k_positives`.
- **Phần cứng:**
  - Kaggle, 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (94,97 GB), 48 lõi CPU logic.
  - Python 3.13.16, torch 2.11.0+cu130.
  - Reranker chạy bf16, `batch_size` 4. Kernel tắt internet.
- **Revision model:** `BAAI/BGE-VL-large@40fb48217f521df22a2a5bf15edd52ed1146ef05`, `Qwen/Qwen3-VL-Reranker-2B@4bd860ac4f15ad1897a214615cccc700f8f71818`
- **Chế độ model:**
  - Model thật: `fallback_components: []`.
  - Cache đầy đủ: `complete: true`, 5.000 dòng, 100 query.
  - Đây là cache verifier trên tune, không phải lượt nộp.
  - Số đo là bf16 trên RTX PRO 6000, không trộn với cache fp16.

## Lệnh đã chạy

```powershell
py -3.14 scripts/kaggle_package.py --username tnina2612 --name a0_cirrtune100_rtx `
    --config configs/verifier_per_condition.yaml --job verifier --scoring holistic `
    --machine-shape NvidiaRtxPro6000 --competition generalist-gaming-agent `
    --offline-deps tnina2612/cs419-offline-deps --kernel-slug cs419-verifier-rtx
kaggle kernels push -p "$PWD\outputs\kaggle_bundle\kernel" --accelerator NvidiaRtxPro6000
kaggle kernels output tnina2612/cs419-verifier-rtx -p outputs/kaggle_runs/a0_cirrtune100_rtx
# Báo cáo do kernel tự chạy: scripts/eval_verifier.py --subset tune --query-ids <cirr_split/tune.json>
```

## Kết quả

Số liệu lấy từ `out/a0_cirrtune100_rtx/report/verifier_report.json`. Trộn dùng α = 0,8, `clone_similarity_threshold` 0,965 và `negation_boost_penalty` 0,15. Chưa có gate: chấm và trộn cả 50 ứng viên.

| Độ đo (holistic, sau trộn) | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,56 | 0,6635 | 0,67805 | 0,68005 | 0,68027 |
| Recall | 0,56 | 0,81 | 0,91 | 0,94 | 0,95 |

| Độ đo (stage 1, cùng 100 query) | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,45 | 0,5685 | 0,57243 | 0,57955 | 0,58109 |
| Recall | 0,45 | 0,76 | 0,79 | 0,89 | 0,95 |

**Chỉ dùng verifier, không trộn:** mAP@10 0,65405, R@1 0,55, R@10 0,88.

**ΔAP@10 sau trộn (holistic − stage 1), CI 95% bootstrap theo nhóm:**

| Tập | Δ | CI 95% | Tốt hơn / kém hơn / bằng |
| :--- | ---: | :--- | :--- |
| Tất cả (100) | **+0,1056** | [+0,0401; +0,1719] | 29 / 17 / 54 |
| Negation (10) | +0,0083 | [−0,1333; +0,1583] | 2 / 2 / 6 |

**Từng cặp ảnh đúng với ảnh gần đúng** (157 cặp có cả hai ảnh trong pool, thuộc 61 query; 242 cặp có ảnh gần đúng nằm ngoài top-50):

| Phương án | Thắng | Thua |
| :--- | ---: | ---: |
| Stage 1 | 0,8408 | 0,1592 |
| Holistic | 0,9045 | 0,0955 |

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 2.555.148.545 (`exact_pytorch`) |
| Tốc độ chấm | 28,88 cặp/s (5.000 cặp) |
| Độ trễ trung bình / truy vấn, chỉ rerank 50 ứng viên (ms) | 1.731,258 (trung vị 1.731,92) |
| Độ trễ P95 / truy vấn, chỉ rerank (ms) | 2.566,609 |
| Độ trễ stage 1 / truy vấn (ms) | trung bình 13,459, P95 22,62 (4.181 query) |
| VRAM đỉnh | 4.491,79 MB khi chấm; 842,78 MB ở stage 1 |
| RAM đỉnh (RSS) | 2.537,44 MB khi chấm; 3.094,41 MB ở stage 1 |
| Thời gian nạp reranker | 159.333,1 ms |
| Indexing offline (tách riêng) | 22,4765 s cho 2.297 ảnh (102,2 ảnh/s) |
| Thời gian kernel | khoảng 13 phút chạy (RUNNING 19:17 → COMPLETE 19:30), sau khoảng 32 phút xếp hàng |

## Nhận xét

- **Holistic cải thiện rõ trên tập tune:** mAP@10 tăng +0,106 và CI không chứa 0. R@1 tăng từ 0,45 lên 0,56, R@10 từ 0,79 lên 0,91. Mức tăng cùng hướng với lượt P0 trên shard 0/14 (`2026-11-25-p0-rerank-cirr-val-subset.md`). Lượt này là bf16 trên GPU khác, với 100 query tune khác, nên không so trực tiếp con số.
- **Trộn với stage 1 tốt hơn chỉ dùng verifier** (0,678 so với 0,654 mAP@10), nên α = 0,8 vẫn có ích.
- **Tập negation chưa cho thấy lợi ích:** +0,008, nhưng chỉ có 10 query và CI rộng. Đây chính là chỗ per-condition (H2) cần chứng minh.
- **Vẫn có 17 query bị kém hơn stage 1.** Cần xem các trường hợp này khi phân tích lỗi cho Job 3.
- Mỗi query mất khoảng 1,7 s cho 50 ứng viên, phù hợp ước lượng từ Job 1. Nạp model trên RTX lần này mất 159 s.

## Bước tiếp theo

- Đưa cache `verifier__a0_cirrtune100_rtx_holistic.jsonl` (kèm meta) và shortlist cho Khoa để replay độ sâu rerank và gate.
- Job 3: khi có bộ dev đa ảnh, nhãn, shortlist và file điều kiện, chạy `--scoring both` với cùng config bf16 rồi quét cách gộp trên tune.
- Không chọn tham số nào khác dựa trên 100 query này ngoài những gì kế hoạch cho phép. Holdout 100 query (`cirr_split/holdout.json`) để dành cho bước xác nhận.
