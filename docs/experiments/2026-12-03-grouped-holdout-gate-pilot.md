# 2026-12-03 — Pilot gate trên holdout CIRR theo cụm ảnh

- **Người chạy:** Codex.
- **Câu hỏi:** Kiểm tra luồng lọc theo manifest bằng model thật và đo tốc độ chấm trên GPU local.
- **Commit:** `720b58b`, cây làm việc có thay đổi chưa commit. Dùng lại `stage1.jsonl` và `stage1_meta.json` từ index CIRR val BGE-VL đã có. Chấm Qwen mới cho pilot.
- **Config:** `configs/bge_qwen_full_top50.yaml` và `configs/p1_rerank_gate_margin.yaml`, cùng pool và fusion. DAG head tắt.
- **Dữ liệu:** 16 truy vấn lấy từ 826 query holdout CIRR val với seed 42. Tập holdout tách các ảnh thuộc `img_set` khỏi tập tune mới và loại ID truy vấn ở các shard `0/14` và `7/14`. Tổng cộng **800 cặp** được chấm.
- **Phần cứng:** RTX 4050 Laptop 6 GB, Python 3.13.5, bf16, batch 4, `max_pixels = 262144`.
- **Chế độ model:** Không fallback. Tổng **2.555.148.545** tham số, `exact_pytorch`. ZIP xuất từ tập con và có `valid_for_submission: false`.

## Lệnh đã chạy

```powershell
$pilot = 'artifacts/cirr_grouped_gate_pilot'
$work = "$pilot/work"
python scripts/make_cirr_holdout.py --data-dir data/CIRR --output-dir $pilot --tune-count 16 --holdout-count 16
# Copy stage1.jsonl and stage1_meta.json from outputs/p0_cirr_val_rerank/work to $work.
python scripts/run_retrieval.py --phase rerank --config configs/bge_qwen_full_top50.yaml `
    --work-dir $work --query-ids "$pilot/holdout.json" --score-full-pool
foreach ($mode in @('bge_qwen_full_top50', 'p1_rerank_gate_margin')) {
    python scripts/run_retrieval.py --phase fuse --dataset-type cirr --data-dir data/CIRR --split val `
        --work-dir $work --query-ids "$pilot/holdout.json" --top-k 50 --config "configs/$mode.yaml" `
        --output-dir "outputs/cirr_grouped_gate_pilot/$mode"
}
```

## Kết quả

| Cấu hình | Recall@1 | Recall@5 | Recall@10 | Recall@50 | mAP@10 | Ứng viên chấm TB | Độ trễ TB ước tính | P95 ước tính |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rerank đủ 50 | 0,4375 | 1,0000 | 1,0000 | 1,0000 | 0,6479 | 50,00 | 12,48 s | 16,56 s |
| Gate P1 | 0,4375 | 0,9375 | 0,9375 | 1,0000 | 0,6323 | 21,56 | 5,65 s | 14,91 s |

Pha Qwen chấm đủ 50 mất **12,31 s/truy vấn thực đo**, tương đương khoảng **4,06 cặp/s** chưa tính nạp model. Pha này dùng đỉnh **4.475 MB VRAM** và **1.989 MB RAM tiến trình**. Số thời gian của P1 lấy từ replay, chưa đo trực tiếp khi chạy riêng gate trên GPU.

Pilot xác nhận CLI nhận đúng 16 ID từ manifest, ghi hash vào diagnostics và gắn cờ ZIP tập con. P1 bỏ lỡ top-10 ở một truy vấn so với chấm đủ pool. Mẫu 16 truy vấn đủ kiểm đường chạy và ước thời gian, còn quyết định chọn gate cần tập lớn hơn. Với tốc độ đã đo, chấm đủ 50 cho 128 truy vấn mất khoảng 26 phút ở pha Qwen trước thời gian nạp model và các pha khác.

## Kiểm tra tích hợp RRF

Chạy `--phase stage1` bằng BGE-VL thật ở strict mode trên 4 truy vấn và 22 ảnh demo tổng hợp. Dùng cùng index cho đối chứng và RRF, với pool 8 ảnh để phù hợp kích thước gallery. Ba truy vấn một ảnh giữ nguyên ID xếp hạng và điểm tầng 1. Truy vấn hai ảnh chạy qua nhánh RRF và cho cùng danh sách ID trên demo này. Kết quả xác nhận đường chạy, còn lợi ích truy hồi cần đo trên bộ dev nhiều ảnh.
