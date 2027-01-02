# 21/12/2026 — Huấn luyện LoRA V8 và phân tích trộn điểm

**Trộn điểm giúp V8 trên Visual 1.212 nhưng làm giảm điểm nhóm hai ảnh tham chiếu.** Trên toàn tập, mAP@10 tăng từ 48,43% lên 51,21%. NegRecall@10 cũng tăng từ 9,29% lên 11,18%, nghĩa là thêm ảnh âm lọt vào top 10.

## Huấn luyện và chọn checkpoint

- [Lịch V8](#lịch-v8) lọc nhãn, tăng hạng LoRA và luân phiên CIRR qua ba epoch. Tập train có 31.205 truy vấn, gồm 220 câu OACIRR Fashion. Trong 1.389 bước, nhóm dùng 22.197 lượt truy vấn và 129.962 lượt cặp.
- Commit `2f762c4` có thay đổi cục bộ. Seed 42, batch 16 truy vấn, BF16, tính loss bằng FP32. Train mất 2 giờ 27 phút 54 giây trên một RTX PRO 6000 Blackwell. [Manifest](../../artifacts/kaggle/cir-reranker-lora/download-v8/output/cir_reranker_v8/run_manifest.json) ghi 3.571.807.232 tham số, trong đó 34.865.152 tham số LoRA, `fallback_mode: false` và `valid_for_submission: false` theo [ADR 0019](../decisions/0019-reranker-lora-v8.md).

| CIRR val, 561 truy vấn | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: |
| Overall sau trộn | 0,732318 | 0,743063 | 0,744596 |
| mAP@10 | 0,699218 | 0,712014 | 0,712479 |
| Recall@10 | 0,916221 | 0,910873 | 0,909091 |

Nhóm chọn epoch 3 trên 561 câu CIRR val, hơn epoch 2 0,001533 Overall. Chỉ epoch đã khóa được chấm trên Visual. [Tổng kết và mã băm](../../artifacts/kaggle/cir-reranker-lora/download-v8/output/cir_reranker_v8/summary.json)

## Kết quả của epoch 3

| Tập | Truy vấn | Overall Stage 1 | Overall rerank | Overall fusion | mAP@10 fusion | Recall@10 fusion |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIRR held | 3.620 | 0,657751 | 0,717420 | 0,747779 | 0,714444 | 0,920994 |
| CIRR val đầy đủ | 4.181 | 0,653288 | 0,718646 | 0,747352 | 0,714181 | 0,919397 |
| MERIT proxy | 110 | 0,658593 | 0,744614 | 0,753652 | 0,722961 | 0,894502 |
| Visual 1.212 | 1.212 | 0,460512 | 0,522725 | 0,545551 | 0,512074 | 0,702263 |
| Visual 1.060 | 1.060 | 0,448868 | 0,511269 | 0,522786 | 0,484338 | 0,678623 |

CIRR val gồm 561 câu chọn checkpoint và 3.620 câu giữ riêng. Với cùng 110 câu MERIT, Overall đạt 0,753652 khi dùng gallery riêng 2.744 ảnh và 0,426085 khi dùng gallery chung 32.334 ảnh.

| Nhóm trong Visual 1.212 | Truy vấn | Overall fusion | mAP@10 fusion | Recall@10 fusion |
| :--- | ---: | ---: | ---: | ---: |
| CIRR | 700 | 0,513406 | 0,468938 | 0,686071 |
| i-CIR | 152 | 0,705907 | 0,710274 | 0,887860 |
| FashionIQ | 120 | 0,529977 | 0,489236 | 0,637596 |
| MERIT | 110 | 0,426085 | 0,386303 | 0,566970 |
| CIRCO | 60 | 0,812635 | 0,896072 | 0,945435 |
| LaSCo | 40 | 0,384113 | 0,357703 | 0,520833 |
| M-FashionIQ | 30 | 0,541583 | 0,504722 | 0,650000 |
| Một ảnh đích | 599 | 0,570043 | 0,536481 | 0,739566 |
| Nhiều ảnh đích | 613 | 0,519286 | 0,488226 | 0,665811 |

## Phân tích trộn điểm

Tính lại trên CPU từ [kết quả đã lưu](../../artifacts/kaggle/cir-reranker-lora/download-v8/output/cir_reranker_v8/eval/visual_1212.json) và nhãn Visual 1.212. Cả ba cách dùng cùng 50 ứng viên, hệ số trộn 0,8.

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

Trong 152 câu i-CIR, 521/641 lượt âm ở top 10 sau trộn đã có trong top 10 của V8. Bước trộn thêm 120 lượt âm, loại 69, sửa đúng thứ tự 257 cặp dương–âm và đảo sai 209 cặp. Với 110 câu hai ảnh tham chiếu, cả mAP@10 lẫn Recall@10 đều giảm.

## Thời gian và bộ nhớ

Chỉ tính rerank và trộn điểm. Độ trễ mỗi câu bằng thời gian lô chia cho số câu trong lô (tối đa 4). RAM là RSS đỉnh, VRAM là mức cấp phát đỉnh của PyTorch.

| Tập | Trung bình (ms) | P95 (ms) | RAM đỉnh (MiB) | VRAM đỉnh (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| CIRR held | 1.618,689 | 1.910,649 | 4.718,87 | 9.639,77 |
| MERIT proxy | 2.863,908 | 3.039,326 | 4.722,96 | 9.799,34 |
| Visual 1.212 | 1.572,389 | 2.826,616 | 5.248,42 | 9.799,77 |
| Visual 1.060 | 1.682,070 | 2.867,178 | 5.266,98 | 9.799,77 |

Dựng index ngoại tuyến mất 582,16 giây cho Visual 1.212 (32.334 ảnh), 576,35 giây cho Visual 1.060 (31.334 ảnh) và 54,09 giây cho MERIT (2.744 ảnh). Truy hồi Stage 1 trên hai tập Visual lần lượt mất 46,53 và 40,63 giây.

## Tái lập

Các script dựng V8 đã gỡ. Notebook trong `artifacts/kaggle/cir-reranker-lora/run-v8/` chứa `reranker_lora_v8.yaml`. [Phiên huấn luyện](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora-v8/versions/1/output)

```powershell
.venv/Scripts/python.exe kaggle/pack_reranker_lora_v8.py
.venv/Scripts/python.exe kaggle/build_reranker_lora_v8.py
kaggle -W kernels push -p artifacts/kaggle/cir-reranker-lora/run-v8 --accelerator NvidiaRtxPro6000 --timeout 32400
```

<details>
<summary>Đối chiếu thứ hạng trên CPU bằng PowerShell</summary>

Cần khôi phục `visual_1212.jsonl` từ đầu ra Kaggle và dùng `data/cir_split_1212_val/queries_val.json` của lượt V8. SHA-256 tương ứng là `304816825a4d4b5acda60de098cded6d50b0c26e73e004225e90993b3769e137` và `41eda9b333e457f299879b9ebeef80ac0ef03d0bc5a3f03f570a68fc874a1d27`.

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

</details>

## Lịch V8

[ADR 0019](../decisions/0019-reranker-lora-v8.md) ghi nguồn dữ liệu và ngân sách. Bảng sau mô tả lịch dự kiến trước khi huấn luyện.

Bản ghép `data/cirr_distill_visual500_oacirr_query_aware_train` có 31.205 query. Đối chiếu gói nền và gói OACIRR trên Kaggle với bản ghép trước khi sinh nhãn. Đã loại 260 ID, xử lý 132 ảnh trùng GT, 76 ảnh trùng Qwen, 25 xung đột MERIT trên 20 query, đối chiếu 41 alias và bỏ 1.004 âm CIRR. Còn 7.000 dương Qwen trên 1.850 query. OACIRR giữ 220 đích gốc, 8 dương đã rà và 1.980 âm.

Lặp 4.399 query gồm 1.419 CIRR nhiều đích, 1.737 MERIT, 380 FashionIQ, 470 M-FashionIQ, 104 LaSCo, 69 CIRCO và 220 OACIRR. Xáo 26.806 CIRR một đích bằng seed 42, lấy ba lát rời nhau mỗi lát 3.000. Tổng 13.399 query phân biệt và 22.197 lượt. Mỗi epoch có 6.903 query có âm, hệ số a = 7.399/6.903. Batch cuối 7 query. AdamW và cosine liên tục với 42 bước warmup.

| Epoch | Lượt cặp | So sánh | Bước cuối |
| --- | ---: | ---: | ---: |
| 1 | 43.329 | 53.712 | 463 |
| 2 | 43.301 | 53.684 | 926 |
| 3 | 43.332 | 53.715 | 1.389 |

### Đánh giá và thời gian

Notebook riêng tư chạy offline, BF16 và loss FP32. Khôi phục gần nhất ở `last`, trạng thái epoch tách riêng. Ngừng nhận bước mới trước phút 415, giới hạn cứng train 420 phút tính từ đầu phiên. Chỉ chấm các epoch đã lưu đủ. Dùng cùng shortlist 50 trên CIRR val 561, chọn theo Overall sau trộn 0,8 rồi mAP@10, Recall@10, epoch sớm hơn. Lưu `eval/selection.json` trước khi chấm 3.620 query còn lại. Ghép lại đúng 4.181 query với kết quả tune đã có. Held-out tách theo query, có thể chung nhóm ảnh với tune.

Tiếp theo chấm MERIT proxy, Visual500 mở rộng 1.212 query gồm 152 i-CIR, rồi Visual500 1.060 trên gallery cũ để so sánh. Tách nguồn, số tham chiếu, số đích, độ phủ Top-50 và số đích mới vào Top-10. Chỉ tính Ling_Sens khi có nhóm paraphrase phù hợp. Chi phí dựng index tách khỏi rerank và fusion tính bình quân theo batch 4. Dừng đánh giá ở phút 530, giới hạn tiến trình 535 phút và phiên Kaggle 540 phút. Tập chấm dở không được dùng chọn checkpoint. Thời gian đủ để chấm hết còn phụ thuộc tốc độ GPU.

### Đối chiếu V7

Trong 6.903 query V8 có âm mỗi vòng, 4.417 CIRR và 1.634 MERIT đã dùng hệ số 1. M-FashionIQ có 470 query với âm lấy từ top 4 chưa xác minh nên giữ 0,2. LaSCo và CIRCO có 93 và 69 query dùng âm tạm thời nên giữ 0,3. Xem [nguồn nhãn V7](2026-12-19-reranker-lora-v7.md#khóa-dữ-liệu-và-kiểm-tra-nguồn-nhãn). OACIRR có 220 query dùng 0,5. Trung bình hệ số trên query có âm là 0,9132. Nếu đặt tất cả bằng 1, tổng hệ số tăng khoảng 9,5% nhưng riêng M-FashionIQ tăng gấp năm. Đây là so sánh hệ số trước khi nhân loss, không đo độ lớn gradient.

Từ các histogram hiệu chuẩn và đường cong trong `download-v7-resume/quick-save-cirr-merit/cir_reranker/eval`, tính trung bình điểm yes trừ tỷ lệ nhãn dương, có trọng số theo số cặp mỗi bin. Chênh lệch CIRR +0,10679, MERIT −0,09207. Chỉ 7,03% và 6,00% cặp trong shortlist có nhãn, nên không suy rộng cho toàn bộ ứng viên.

Replay ranking fusion trên cùng ID từ `outputs/kaggle_v3_visual500/download-v1/cir_visual500` cho kết quả dưới đây. Dùng lịch V7 dựng lại với load_v7 để xác định giao, không coi phần giao là tập kiểm tra độc lập.

| Nhóm | Overall V5 | Overall V7 |
| --- | ---: | ---: |
| 1.060 | 0,528119 | 0,525032 |
| 260 trùng V7 | 0,498116 | 0,511555 |
| 800 ngoài train V7 | 0,537571 | 0,528923 |

Trên 491 query nhiều đích, V5 đạt mAP@10 0,445630 và Recall@10 0,617864. V7 lần lượt đạt 0,444878 và 0,626288. Dữ liệu này chưa xác định tác động nhân quả của riêng trọng số âm.
