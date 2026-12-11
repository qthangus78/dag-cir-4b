# 2026-12-11 — Đo tốc độ verifier holistic trên Kaggle RTX PRO 6000 (Job 1)

- **Người chạy:** Phúc (kernel `tnina2612/cs419-verifier-rtx`, version 2), Claude Code thực hiện thao tác
- **Câu hỏi / giả thuyết:** Chấm một cặp (query, ứng viên) bằng Qwen3-VL-Reranker-2B trên GPU Kaggle mất bao lâu? Cần con số này để lập lịch GPU cho Job 2, Job 3 và holdout (`docs/handoff/verifier-gpu-runbook.md`). Đây là **lượt đo thử**, không phải lượt so sánh phương pháp.
- **Commit:** `9e03a43` (**bẩn**: nhánh `phuc/verifier-per-condition` chưa commit. Code chạy trên Kaggle là bản trong dataset `tnina2612/cs419-cir-code`, version 2)
- **Config:** `configs/verifier_per_condition.yaml` (bf16), `config_id` `35d250a942ca279d`. Không ghi đè. Tham số job: `--scoring holistic --limit 4`
- **Dữ liệu / split:**
  - CIRR val (mirror `anhngzv/cirr-cir`), gallery 2.297 ảnh.
  - Stage 1 (A0, BGE-VL gốc, không dùng DAG head) chạy trên toàn bộ 4.181 query.
  - Tune 100 query lấy bằng `make_cirr_holdout.py`, seed 42.
  - Chỉ **4 query đầu** của tune được chấm đủ pool 50 ứng viên: `12156`, `12503`, `12633`, `12673`.
- **Phần cứng:**
  - Kaggle, 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (94,97 GB VRAM), 48 lõi CPU logic, Linux 6.18.55.
  - Python 3.13.16, torch 2.11.0+cu130, transformers 5.24.1.
  - Reranker chạy bf16, `batch_size` 4, `max_pixels` 262144.
  - Kernel **tắt internet**: wheel và weights lấy từ output kernel `tnina2612/cs419-offline-deps`.
- **Revision model:** `BAAI/BGE-VL-large@40fb48217f521df22a2a5bf15edd52ed1146ef05`, `Qwen/Qwen3-VL-Reranker-2B@4bd860ac4f15ad1897a214615cccc700f8f71818` (trường `model_revisions` trong meta cache)
- **Chế độ model:**
  - Model thật: `fallback_components: []` ở cả stage 1 và verifier.
  - Đây là cache verifier, không phải lượt nộp, nên không có trường `valid_for_submission`.
  - Cache **chưa đủ** (`complete: false`, `limit: 4`). Metric bên dưới chỉ để kiểm tra pipeline chạy đúng, **không dùng trong báo cáo**.

## Lệnh đã chạy

```powershell
# Một lần: kernel CPU có internet tải wheel và weights
py -3.14 scripts/kaggle_package.py --username tnina2612 --name deps --config configs/verifier_per_condition.yaml `
    --job deps --kernel-slug cs419-offline-deps --out outputs/kaggle_bundle_deps
kaggle kernels push -p "$PWD\outputs\kaggle_bundle_deps\kernel"

# Job 1
py -3.14 scripts/kaggle_package.py --username tnina2612 --name vprobe_cirr_rtx `
    --config configs/verifier_per_condition.yaml --job verifier --scoring holistic --limit 4 `
    --machine-shape NvidiaRtxPro6000 --competition generalist-gaming-agent `
    --offline-deps tnina2612/cs419-offline-deps --kernel-slug cs419-verifier-rtx
kaggle datasets version -p "$PWD\outputs\kaggle_bundle\code" --dir-mode zip -m "verifier: model revisions in meta"
kaggle kernels push -p "$PWD\outputs\kaggle_bundle\kernel" --accelerator NvidiaRtxPro6000
kaggle kernels output tnina2612/cs419-verifier-rtx -p outputs/kaggle_runs/vprobe_cirr_rtx
```

## Kết quả

Số liệu lấy từ `out/vprobe_cirr_rtx/report/verifier_report.json`. Chỉ có **4 query và 4 cặp đúng đủ / gần đúng**, quá ít để kết luận gì về chất lượng. Báo cáo không tính CI vì có ít hơn 10 nhóm.

| Độ đo (holistic, sau trộn α = 0,8) | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,5 | 0,70833 | 0,70833 | 0,70833 | 0,70833 |
| Recall | 0,5 | 1,0 | 1,0 | 1,0 | 1,0 |

Stage 1 trên cùng 4 query: mAP@10 0,6875. ΔAP@10 sau trộn là +0,0208, với 1 query tốt hơn, 0 query kém hơn và 3 query bằng.

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 2.555.148.545 (BGE-VL-large 427.616.513 + Qwen3-VL-Reranker-2B 2.127.532.032, `exact_pytorch`) |
| Tốc độ chấm | **24,71 cặp/s** (200 cặp, 50 ứng viên mỗi query) |
| Độ trễ trung bình / truy vấn, chỉ rerank 50 ứng viên (ms) | 2.023,4 (trung vị 1.877,3) |
| Độ trễ P95 / truy vấn, chỉ rerank (ms) | 2.465,0 |
| Độ trễ stage 1 / truy vấn (ms) | trung bình 13,461, P95 22,293 (4.181 query) |
| VRAM đỉnh | 4.478,19 MB khi chấm; 842,78 MB ở stage 1 |
| RAM đỉnh (RSS) | 2.484,17 MB khi chấm; 3.034,16 MB ở stage 1 |
| Thời gian nạp reranker | 130.694,2 ms (đọc từ input kernel, không có cache ấm) |
| Indexing offline (tách riêng) | 23,578 s cho 2.297 ảnh (97,42 ảnh/s), FlatIP |
| Thời gian kernel | khoảng 10 phút chạy (RUNNING 18:30 → COMPLETE 18:40), sau khoảng 14 phút xếp hàng |

## Nhận xét

- **Tốc độ:** 24,71 cặp/s nhanh hơn khoảng 6 lần so với khoảng 4,06 cặp/s trong [pilot holdout](2026-12-03-grouped-holdout-gate-pilot.md). Rerank đủ 50 ứng viên mất khoảng 2 s/query.
- **Chi phí cố định:** nạp model chiếm khoảng 2 phút mỗi kernel, dài hơn cả phần chấm của lượt thử này. Job lớn nên gom nhiều query vào một kernel.
- **Đường offline chạy được:** cài wheel bằng `--no-index`, nạp weights với `HF_HUB_OFFLINE=1`, nhận đúng GPU. Lần đẩy đầu (version 1) dừng vì mirror để annotation ở `CIRR/cirr/captions`. Đã sửa bằng một thư mục symlink (`kaggle/kernel_entry.py::_cirr_root`).
- **Không dùng được cho báo cáo hiệu năng:** số đo trên RTX PRO 6000 (96 GB) không đại diện cho phần cứng báo cáo (RR-05). Bf16 ở đây cũng là cấu hình khác với fp16 trên T4.
- **Lưu ý về meta:** `session_stats_this_run.fallback_queries` ghi 4 dù không có query nào fallback. Lỗi nằm ở bộ đếm: lượt chạy chỉ có holistic nhưng vẫn đếm cả fallback của per-condition. Đã sửa trong `scripts/score_verifier_cache.py` sau lượt này. Báo cáo ghi `fallback 0 query`, đúng.

## Bước tiếp theo

- **Ước lượng thời gian với 24,71 cặp/s, 50 ứng viên mỗi query:**
  - Job 2 (100 query tune, holistic) cần khoảng 3,5 phút chấm, cộng khoảng 2 phút nạp model và khoảng 1 phút stage 1.
  - Toàn bộ CIRR val (4.181 query) holistic cần khoảng 2,4 giờ.
  - Per-condition tốn thêm (số điều kiện) lượt gọi cho mỗi cặp.
- Chạy Job 2 bằng cùng lệnh, bỏ `--limit 4` (`--name a0_cirrtune100_rtx`).
- Job 3 chờ bộ dev, nhãn và file điều kiện từ các thành viên khác.
