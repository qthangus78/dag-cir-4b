# 2026-12-14 — Ảnh hưởng của việc gộp gallery CIRR train và val

- **Người chạy** Codex trên máy cục bộ, commit `d800681`, cây Git có thay đổi.
- [Phiên CPU trên Kaggle](../../artifacts/kaggle/cirr-stage1-merged-gallery/run-cpu/cirr-stage-1-merged-gallery-cpu.ipynb) đã hủy. Các số liệu dưới đây được đo trên máy cục bộ.
- **Câu hỏi** Khi giữ nguyên 4.181 truy vấn val và thêm 16.939 ảnh train vào 2.297 ảnh val, Stage 1 mất bao nhiêu điểm?
- **Nguồn** [Benchmark Shared Qwen v1](2026-12-12-cirr-shared-qwen-full-benchmark.md), [ZIP cục bộ](../../artifacts/kaggle/cirr-shared-qwen-full-benchmark/output-v1/cirr_shared_qwen_benchmark.zip). Dùng lại vector từ `configs/shared_qwen_huy_phuc.yaml`, FAISS FlatIP, 2.048 chiều, float32. Tìm 501 ảnh rồi loại ảnh tham chiếu, giữ tối đa 500 để khảo sát độ phủ. Chấm các metric chính trên 50 ảnh đầu.
- **Phạm vi** Đo lại Stage 1, không chạy verifier hay trộn điểm. Mỗi truy vấn chỉ có một ảnh đúng theo `target_hard` của val. Ảnh train phù hợp về ngữ nghĩa cũng không được tính điểm. Đã kiểm tra ID hai gallery không trùng và top 50 trên val khớp từng vị trí với bản gốc cho cả 4.181 truy vấn.
- **Chế độ** Manifest gốc ghi `fallback_mode: false`, `valid_for_submission: false` vì đây là benchmark phát triển. Lượt này chỉ đánh giá cục bộ, không xuất bài nộp.
- **Máy đo** AMD Ryzen 7 7435HS, RAM khả dụng cho hệ điều hành 23,69 GiB, Python 3.13.5, NumPy 2.5.4, FAISS 1.16.0, từng truy vấn một.

## Kết quả

Chênh lệch tính bằng điểm phần trăm từ số liệu trước khi làm tròn.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| mAP val | 48,39% | 59,80% | 61,00% | 61,44% | 61,53% |
| mAP train + val | 30,73% | 39,68% | 41,00% | 41,75% | 41,97% |
| Δ mAP | −17,65 | −20,11 | −19,99 | −19,69 | −19,56 |
| Recall val | 48,39% | 78,26% | 87,20% | 94,14% | 97,08% |
| Recall train + val | 30,73% | 54,65% | 64,43% | 76,18% | 83,90% |
| Δ Recall | −17,65 | −23,61 | −22,77 | −17,96 | −13,18 |
| Số truy vấn mất ảnh đích khỏi top K | 738 | 987 | 952 | 751 | 551 |

**Overall Score** giảm từ 65,33% xuống 45,56%, tức 19,77 điểm phần trăm hay 30,27% tương đối. NegRecall@10 giảm từ 32,80% xuống 12,25%. Chỉ các ảnh âm đã gắn nhãn ở val được tính trong chỉ số này nên mức giảm không chứng minh khả năng phân biệt ảnh âm tốt hơn.

| Hiệu năng | Val | Train + val |
| :--- | ---: | ---: |
| Tìm kiếm và lọc trung bình mỗi truy vấn | 2,17 ms | 14,31 ms |
| P95 | 2,75 ms | 23,12 ms |

RAM đỉnh toàn tiến trình là 483,30 MiB, không dùng GPU khi đo lại. Thời gian trên chỉ tính chuẩn hóa vector truy vấn, tìm kiếm và lọc. Benchmark gốc ghi nhận 3.536.942.080 tham số toàn pipeline và thời gian lập chỉ mục offline là 308,41 giây cho train, 23,10 giây cho val. Lượt này nạp vector có sẵn.

## Nhận xét

Trung bình 7,41/10 ảnh đầu đến từ train. Ảnh đích của truy vấn `12237` tụt từ hạng 1 xuống 11 và của `12316` từ 1 xuống 76. Số truy vấn có ảnh đích trong top 50 giảm từ 4.059 xuống 3.508. Nếu chỉ xếp hạng lại 50 ảnh này thì Recall@50 vẫn là 83,90%.

## Bước tiếp theo

Có thể thử tăng số ứng viên **nội bộ** trước rerank, giữ đầu ra tối đa 50. Recall trên gallery gộp đạt 90,10% ở 100 ứng viên, 94,50% ở 200 và 97,61% ở 500. Cần ít nhất 381 ứng viên để phủ 4.059 truy vấn như top 50 cũ trên tập này. Cần đo lại chất lượng sau rerank và chi phí khi mở rộng tập ứng viên.

## Lệnh đã chạy

<details>
<summary>PowerShell tại thư mục gốc của repo</summary>

```powershell
@'
from pathlib import Path
from zipfile import ZipFile
import io, json, time, faiss, psutil
import numpy as np
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import QueryPrediction
from src.evaluation.metrics import evaluate_predictions
from src.models.backbones import l2_normalize

ds = CIRRDataset(Path("data/CIRR"), split="val", for_training=False)
refs = {q.query_id: set(q.reference_ids) for q in ds.queries}
z = ZipFile("artifacts/kaggle/cirr-shared-qwen-full-benchmark/output-v1/cirr_shared_qwen_benchmark.zip")
def matrix(name: str) -> np.ndarray:
    return np.load(io.BytesIO(z.read(name)), allow_pickle=False)
qids = json.loads(z.read("queries/val_query_ids.json"))
vectors = matrix("queries/val_embeddings.npy")
saved = [json.loads(row) for row in z.read("rankings/stage1.jsonl").splitlines()]
assert sorted(ds.qrels) == qids == [r["query_id"] for r in saved]
assert len(vectors) == len(qids) == 4181
assert all(len(r.positive_ids) == 1 for r in ds.qrels.values())
print(json.loads(z.read("manifest.json"))["fallback_mode"], psutil.virtual_memory().total)
idx = faiss.IndexFlatIP(2048)
ids = []
ranks = []
metrics = []
for split in ("val", "train"):
    base = "gallery/" + split
    ids.extend(json.loads(z.read(base + "/index_metadata.json"))["image_ids"])
    idx.add(matrix(base + "/embeddings.npy"))
    assert len(set(ids)) == idx.ntotal == (2297 if split == "val" else 19236)
    train = set(ids[2297:])
    preds, times, positions, counts = [], [], [], []
    for qid, v in zip(qids, vectors):
        start = time.perf_counter()
        _, rows = idx.search(l2_normalize(v[None, :]), 501)
        hits = [ids[i] for i in rows[0] if ids[i] not in refs[qid]][:500]
        times.append((time.perf_counter() - start) * 1000)
        preds.append(QueryPrediction(qid, hits[:50]))
        target = next(iter(ds.qrels[qid].positive_ids))
        positions.append(hits.index(target) + 1 if target in hits else 501)
        counts.append(len(train.intersection(hits[:10])))
    if split == "val":
        assert [p.ranked_image_ids for p in preds] == [r["image_ids"] for r in saved]
        assert evaluate_predictions(preds, ds.qrels, precision=6) == json.loads(z.read("metrics.json"))["stage1"]
    ranks.append(np.array(positions))
    metrics.append(evaluate_predictions(preds, ds.qrels, precision=10))
    print(idx.ntotal, np.mean(times), np.percentile(times, 95), np.mean(counts), flush=True)
a, b = ranks
assert np.all(a <= b)
for key, value in metrics[0].items():
    other = metrics[1][key]
    print(key, value, other, (other-value)*100, (other/value-1)*100)
for k in (1, 5, 10, 25, 50, 100, 200, 500):
    print(k, sum(a<=k), sum(b<=k), sum((a<=k)&(b>k)))
print("restore", sorted(b)[sum(a<=50)-1], "peak", psutil.Process().memory_info().peak_wset)
print([(i,int(x),int(y)) for i,x,y in zip(qids,a,b) if x==1 and y>10][:5])
'@ | .\.venv\Scripts\python.exe -
```

</details>

## Kiểm tra trùng ảnh giữa hai gallery ngày 14/12

Codex chạy trên cùng máy, commit và cấu hình như trên. Dùng lại xếp hạng val gốc và tìm lại top 50 trên gallery gộp bằng FAISS với cùng tham số. [Lệnh PowerShell cục bộ](../../artifacts/cirr_gallery_overlap_v1/commands.txt) · [Hash từng ảnh](../../artifacts/cirr_gallery_overlap_v1/hashes.json) · [Top 50](../../artifacts/cirr_gallery_overlap_v1/faiss50.json). Phép nhân ma trận theo batch chỉ dùng để tìm ví dụ ban đầu. Các số thống kê về thứ hạng đều dùng FAISS từng truy vấn để xử lý trường hợp đồng điểm nhất quán với lượt trước.

- Không có ID train nào trong `target_hard` hoặc `target_soft` của val. So SHA-256 file và so SHA-256 kích thước kèm pixel RGB sau chuẩn hóa EXIF đều cho 24 nội dung chung, tương ứng 25 ID val và 24 ID train. 53 truy vấn có ảnh đích trùng pixel với train, 39 truy vấn có ảnh tham chiếu trùng pixel với train.
- Sàng lọc các cặp khác pixel bằng pHash 64 bit với khoảng cách Hamming ≤ 6, sau đó lấy sai khác tuyệt đối trung bình RGB ≤ 5 trên thang 255 khi thu về 64 × 64. Có 58 cặp nghi trùng (48 ID val, 58 ID train). Đây là tiêu chí thăm dò, có thể bỏ sót hoặc nhận nhầm.
- Trong 738 truy vấn mất hạng 1, cả 738 đều có ảnh train đứng đầu. Có 14 ảnh đứng đầu trùng pixel với đích và 8 ảnh khác đạt ngưỡng nghi trùng. Chưa xác định tỷ lệ đáp án tương đương về ngữ nghĩa trong 716 trường hợp còn lại.
- Trên toàn bộ 4.181 truy vấn, nếu chấp nhận thêm bản sao train trùng pixel với ảnh đích, số lần đúng hạng 1 tăng từ 1.285 lên 1.301 (30,73% lên 31,12%). Số lần đúng trong top 50 vẫn là 3.508. Đây là phép kiểm tra chẩn đoán, giữ nguyên nhãn và điểm chính thức theo ID.

Đối chiếu trực quan ba ví dụ được chọn để minh họa. Ở mỗi hàng, ảnh đích val ban đầu xếp thứ nhất, ảnh train đứng đầu sau khi gộp.

| Query | Ảnh đích val | Ảnh train | Hạng mới của đích | Nhận xét |
| --- | --- | --- | ---: | --- |
| 33508 | [Chó ngồi giữa hoa](../../data/CIRR/dev/dev-559-0-img0.png) | [Bản sao](../../data/CIRR/train/21/train-431-0-img0.png) | 2 | Trùng cả file và pixel. |
| 12750 | [Người bơi cạnh sứa](../../data/CIRR/dev/dev-1042-3-img0.png) | [Cùng cảnh](../../data/CIRR/train/89/train-1507-3-img0.png) | 2 | Cùng ảnh ở hai kích thước 540 × 333 và 634 × 391. |
| 14915 | [Cốc có hình in](../../data/CIRR/dev/dev-231-0-img0.png) | [Cốc có đế kim loại](../../data/CIRR/train/74/train-4635-1-img0.png) | 16 | Hai ảnh khác nhau, cùng thể hiện cốc trắng có quai cong như yêu cầu. |
