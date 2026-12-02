# 2026-12-03 — So gate P1 với rerank đủ top-50

- **Người chạy:** Codex.
- **Câu hỏi:** Gate P1 đổi mAP và chi phí rerank bao nhiêu khi giữ nguyên công thức fusion?
- **Commit:** `720b58b`, cây làm việc có thay đổi chưa commit. Cả hai lượt dùng cùng cache tầng 1 và cache Qwen từ thí nghiệm trước.
- **Config:** `configs/bge_qwen_full_top50.yaml` và `configs/p1_rerank_gate_margin.yaml`. Cùng backbone, reranker, pool, $α = 0,8$ và `tail_prior_scale = 0`. Đối chứng đặt `adaptive_gate.enabled: false` để chấm toàn bộ pool.
- **Dữ liệu:** CIRR val shard `7/14`, 299 truy vấn. Đây là lượt đo lại trên cache cũ. Shard này dùng chung ảnh trong `img_set` với shard tune cũ, nên kết quả dùng để đánh giá sơ bộ.
- **Phần cứng và model:** Cache gốc đo trên RTX 4050 Laptop 6 GB, bf16. Hai model thật với **2.555.148.545** tham số. `valid_for_submission: false` vì chỉ xuất một tập con.

## Lệnh đã chạy

```powershell
$common = @('--phase','fuse','--dataset-type','cirr','--data-dir','data/CIRR','--split','val',
            '--work-dir','outputs/p0_cirr_val_rerank/work','--shard','7/14','--top-k','50')
foreach ($mode in @('bge_qwen_full_top50','p1_rerank_gate_margin')) {
    python scripts/run_retrieval.py @common --config "configs/$mode.yaml" `
        --output-dir "outputs/gate_control_replay_shard7/$mode"
}
```

## Kết quả

| Cấu hình | Recall@1 | Recall@5 | Recall@10 | Recall@50 | mAP@10 | mAP@50 | Ứng viên chấm TB | Độ trễ TB ước tính | P95 ước tính |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rerank đủ 50 | 0,5385 | 0,8261 | 0,8829 | 0,9632 | 0,6559 | 0,6602 | 50,00 | 12,95 s | 16,41 s |
| Gate P1 | 0,5318 | 0,8094 | 0,8696 | 0,9632 | 0,6459 | 0,6502 | 21,56 | 5,69 s | 13,98 s |

P1 giảm trung bình khoảng **57% lượt chấm** và giảm **0,0100 mAP@10** trên shard này. Độ trễ là ước tính từ số đo từng pha trong cache. Rerank giữ nguyên pool 50 ảnh nên Recall@50 bằng nhau. Lượt chạy trên holdout theo cụm ảnh cần xác nhận mức đánh đổi trước khi khóa gate.
