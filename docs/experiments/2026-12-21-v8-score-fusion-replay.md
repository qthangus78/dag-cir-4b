# 2026-12-21 — Đối chiếu điểm Qwen V8 và fusion trên Visual 1.212

- **Người chạy** Codex.
- **Câu hỏi** Ảnh âm vào top 10 do thứ tự theo điểm yes/no của Qwen V8, do fusion, hay do cả hai?
- **Commit** `2f762c4`, cây Git có thay đổi.
- **Cấu hình nguồn** [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml) và [V8](2026-12-21-reranker-lora-v8.md), adapter epoch 3, hệ số fusion 0,8. Dùng thứ tự đã lưu với cùng 50 ứng viên ở cả ba cột.
- **Dữ liệu** Validation Visual 1.212, gồm 152 truy vấn i-CIR, 613 truy vấn nhiều đích và 110 truy vấn hai ảnh tham chiếu. Nhãn đích và âm lấy từ `data/cir_split_1212_val/queries_val.json`. Một ứng viên chưa có nhãn không tạo cặp dương–âm.
- **Phần cứng** AMD Ryzen 7 7435HS, Python cục bộ. Đọc JSON và chấm trên CPU. Lượt này dùng kết quả suy luận có sẵn nên không có số đo độ trễ suy luận, chi phí lập chỉ mục hay VRAM mới.
- **Chế độ và trạng thái xuất** V8 nguồn dùng 3.571.807.232 tham số, `fallback_mode: false`, `valid_for_submission: false` theo [ADR 0019](../decisions/0019-reranker-lora-v8.md). Lượt đối chiếu chỉ dùng để nghiên cứu và không tạo bản xuất nộp.
- **Truy vết** SHA-256 nhãn `304816825a4d4b5acda60de098cded6d50b0c26e73e004225e90993b3769e137`, SHA-256 xếp hạng `41eda9b333e457f299879b9ebeef80ac0ef03d0bc5a3f03f570a68fc874a1d27`. [Log nguồn V8](2026-12-21-reranker-lora-v8.md).

## Lệnh đã chạy

```powershell
@'
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

from src.data.schemas import QueryPrediction, RelevanceJudgment
from src.evaluation.metrics import evaluate_predictions

root = Path('artifacts/kaggle/cir-reranker-lora/download-v8/output/cir_reranker_v8/eval')
qpath = Path('data/cir_split_1212_val/queries_val.json')
rpath = root / 'visual_1212.jsonl'
reference = json.loads((root / 'visual_1212.json').read_text(encoding='utf-8'))
with rpath.open(encoding='utf-8') as stream:
    rows = {r['query_id']: r for r in map(json.loads, stream)}
queries = {r['query_id']: r for r in json.loads(qpath.read_text(encoding='utf-8'))}
assert len(queries) == 1212 and queries.keys() == rows.keys()
for path in (qpath, rpath):
    with path.open('rb') as stream:
        print(path, file_digest(stream, 'sha256').hexdigest())
cols = ('stage1', 'rerank', 'fusion')
for name, select in (
    ('all', lambda q: True),
    ('i-CIR', lambda q: q['source'] == 'i-CIR'),
    ('multi', lambda q: len(q['positive_ids']) > 1),
    ('refs_2', lambda q: len(q['reference_ids']) == 2),
):
    labels = {}
    predictions = {col: [] for col in cols}
    faults = Counter()
    top_counts = Counter()
    tied_scores = 0
    comparable = 0
    for qid, q in queries.items():
        if not select(q):
            continue
        p, n = set(q['positive_ids']), set(q['hard_negative_ids'])
        assert p and not p & n
        labels[qid] = RelevanceJudgment(query_id=qid, positive_ids=p, hard_negative_ids=n)
        row = rows[qid]
        ranks = {col: {item: i for i, item in enumerate(row[col])} for col in cols}
        s1, raw, fused = (ranks[col] for col in cols)
        assert len(s1) == len(raw) == len(fused) == 50 and s1.keys() == raw.keys() == fused.keys()
        for col in cols:
            predictions[col].append(QueryPrediction(query_id=qid, ranked_image_ids=row[col]))
        a, b = set(row['rerank'][:10]) & n, set(row['fusion'][:10]) & n
        top_counts.update(shared=len(a & b), raw_only=len(a - b), fusion_only=len(b - a))
        positives, negatives = p & raw.keys(), n & raw.keys()
        comparable += bool(positives and negatives)
        for pos in positives:
            for neg in negatives:
                statuses = tuple(r[neg] < r[pos] for r in (raw, fused))
                faults[statuses] += 1
                tied_scores += row['p_yes'][pos] == row['p_yes'][neg]
    print(name, len(labels), comparable, sorted(faults.items()), dict(top_counts), 'ties', tied_scores)
    for col in cols:
        results = evaluate_predictions(predictions[col], labels, precision=6)
        keys = ('mAP@10', 'Recall@10', 'NegRecall@10', 'Overall_Score')
        observed = {k: results[k] for k in keys if k in results}
        for key, value in observed.items():
            assert abs(value - reference[name][col][key]) < 0.00002, (name, col, key)
        print(col, observed)
'@ | .venv/Scripts/python.exe -
```

## Kết quả

| Nhóm | Thứ tự | mAP@10 | Recall@10 | NegRecall@10 ↓ |
| :--- | :--- | ---: | ---: | ---: |
| Toàn bộ | Stage 1 | 0,409720 | 0,582418 | 0,16807 |
| Toàn bộ | Qwen V8 | 0,484281 | 0,686123 | 0,09285 |
| Toàn bộ | Fusion | 0,512074 | 0,702263 | 0,11177 |
| i-CIR | Stage 1 | 0,492762 | 0,683203 | 0,58299 |
| i-CIR | Qwen V8 | 0,609305 | 0,827579 | 0,38974 |
| i-CIR | Fusion | 0,710274 | 0,887860 | 0,42329 |
| Nhiều đích | Qwen V8 | 0,464009 | 0,655107 | 0,10732 |
| Nhiều đích | Fusion | 0,488226 | 0,665811 | 0,12115 |
| Hai ảnh tham chiếu | Qwen V8 | 0,394178 | 0,577879 | 0,08982 |
| Hai ảnh tham chiếu | Fusion | 0,386303 | 0,566970 | 0,09657 |

Đếm mỗi lần một ID âm có nhãn xuất hiện trong top 10 của một truy vấn. Một cặp đảo là một âm có nhãn đứng trước một dương có nhãn khi cả hai cùng có trong shortlist. Cột cặp cộng trên mọi truy vấn đủ điều kiện và mọi cặp, nên có thể đổi theo hướng khác với NegRecall@10.

| Nhóm | Âm top 10 ở cả hai | Chỉ ở Qwen V8 | Chỉ ở fusion | Cặp đảo cả hai | Chỉ đảo ở Qwen V8 | Chỉ đảo ở fusion |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Toàn bộ | 715 | 81 | 201 | 772 | 288 | 252 |
| i-CIR | 521 | 69 | 120 | 660 | 257 | 209 |
| Nhiều đích | 489 | 69 | 123 | 716 | 259 | 232 |
| Hai ảnh tham chiếu | 32 | 5 | 7 | 17 | 9 | 4 |

## Nhận xét

Fusion nâng mAP@10 trên i-CIR đồng thời tăng tỷ lệ âm có nhãn trong top 10. Trong 641 lượt âm top 10 sau fusion, 521 lượt đã ở top 10 của Qwen V8 và 120 lượt xuất hiện thêm. Nếu xét mọi cặp dương–âm có nhãn trong shortlist i-CIR, fusion sửa 257 cặp và làm đảo 209 cặp. Số cặp đảo chung còn lại là 660.

Với `icir:antique_wooden_secretary_desk:2:2`, fusion đưa âm từ hạng 3 lên hạng 1 và đích hạng 1 xuống hạng 2. Với `icir:berlin_wall_kissing:1:1`, fusion đưa đích từ hạng 2 lên hạng 1 và âm hạng 1 xuống hạng 2. Hai ví dụ dựa trên nhãn và thứ tự đã lưu.

Đây là phép đối chiếu thứ hạng trên validation. Kết quả định vị được lỗi đã có trước fusion và lỗi xuất hiện sau fusion. Điểm số lưu sẵn chưa xác định được lỗi trước fusion nằm ở ảnh đầu vào, biểu diễn ẩn, cách đọc điểm hay tín hiệu huấn luyện.

## Bước tiếp theo

So đối chứng chỉ dùng điểm và đối chứng đọc hidden state Qwen trên cùng shortlist, cùng tập train và cùng hàm mất mát. Dùng thí nghiệm độ phân giải để kiểm tra ảnh nhỏ trước khi cân nhắc thêm encoder. Chọn checkpoint theo [rule train và dữ liệu](../../.agents/rules/training-data.md).
