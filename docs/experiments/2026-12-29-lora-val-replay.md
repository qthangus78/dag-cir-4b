# 2026-12-29 — Tách tác động của hai LoRA và kiểm kê cặp train

**Trên 1.403 câu val**, Overall tăng 0,008032 khi thay WeMM gốc bằng V2-D và giữ V12-D. Khi giữ danh sách V2-D và thay V10 bằng V12-D, Overall tăng 0,011477. [Kiểm kê train](#kiểm-kê-train) cho 13.820 so sánh dương–âm trên 3.278 câu.

- Tính lại [lượt gốc](2026-12-29-wemm-v2d-v12d.md) trên CPU với AI hỗ trợ, commit `2c6b361` có thay đổi. Giữ [V2-D](../../configs/wemm_lora_v2d.yaml), [V12-D](../../configs/reranker_lora_v12d.yaml) và cách trộn. AMD64 Family 25 Model 68, Python 3.13.5, NumPy 2.5.4.
- Val có 62.434 ảnh. Kiểm kê `data/cir/train` từ nhãn sẵn có, không dùng PinPoint. Lượt gốc có `fallback_mode: false`, 3.987.925.824 tham số, chưa đo độ trễ trung bình, P95 và RAM đỉnh. `valid_for_submission: false`, nguồn train còn chờ TA.
- Sau khi chọn cấu hình, bootstrap ghép cặp 4.000 lần theo ảnh đầu hoặc đối tượng i-CIR, seed 42. Tính lại trung bình điều hòa mỗi lần. Khoảng 95% chưa hiệu chỉnh đa so sánh.

## Tác động của từng LoRA trên 100 ứng viên

Với hai ảnh, truy hồi đổi cả adapter lẫn cách trình bày từ A sang D. [Đối chiếu cùng cách trình bày](#cosine-trên-val) giúp tách hai thay đổi.

| Nhóm val | Số câu | V2-D thay WeMM gốc, Δ Overall [95%] | V12-D thay V10, Δ Overall [95%] |
| --- | ---: | ---: | ---: |
| Toàn bộ | 1.403 | +0,008032 [+0,004145 đến +0,012151] | +0,011477 [+0,006096 đến +0,016862] |
| Một ảnh tham chiếu | 1.293 | +0,002591 [+0,000023 đến +0,005243] | +0,011181 [+0,005584 đến +0,016949] |
| Hai ảnh tham chiếu, MERIT | 110 | +0,072304 [+0,034874 đến +0,111835] | +0,014963 [−0,001335 đến +0,033619] |
| Một ảnh đúng | 711 | +0,009165 [+0,003217 đến +0,016025] | +0,014051 [+0,004855 đến +0,023615] |
| Từ hai ảnh đúng | 692 | +0,006856 [+0,002262 đến +0,012030] | +0,009000 [+0,003106 đến +0,015383] |
| Một tham chiếu, từ hai ảnh đúng | 627 | +0,001671 [−0,000803 đến +0,004190] | +0,007698 [+0,001479 đến +0,014147] |

`ranking_lora.json` cho Overall 0,566479 ở 100 ảnh. Khi đổi truy hồi, ảnh đúng của `merit:train:9380` từ ngoài top 50 lên hạng 1, còn `fashioniq:B001ET7H3O:B00BQ33DLI:mmt` từ hạng 1 xuống 3.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,515324 | 0,505236 | 0,524022 | 0,541119 | 0,544413 |
| Recall | 0,320505 | 0,607994 | 0,719013 | 0,826974 | 0,879042 |

<details>
<summary>Đối chiếu độ mạnh LoRA ở 70 và 100 ứng viên</summary>

| Thay đổi | Ứng viên | Δ Overall | Khoảng 95% |
| --- | ---: | ---: | ---: |
| V2-D 1,0 so với 0,5, giữ V10 | 100 | −0,001365 | [−0,003991 đến +0,001143] |
| V2-C 1,0 so với 0,5, giữ V10 | 100 | +0,000928 | [−0,003891 đến +0,005536] |
| V2-C so với V2-D cùng 0,5, giữ V10 | 100 | +0,000344 | [−0,002255 đến +0,002942] |
| V12-D 0,75 so với 1,0, giữ V2-D 0,5 | 70 | −0,004979 | [−0,008048 đến −0,002053] |
| V12-D 0,5 so với 1,0, giữ V2-D 0,5 | 70 | −0,008421 | [−0,012688 đến −0,004178] |

Hai dòng cuối khớp [lock.json](../../artifacts/kaggle/cs419-v12d-strength/run-v1/v12d_strength/lock.json). Chưa đo V2-D ở 0,75.

</details>

## Chẩn đoán top 10 ở độ sâu 80

Với [80 ứng viên](2026-12-29-wemm-v2d-v12d-rounds.md), 727 câu đúng hạng 1, 252 câu thiếu đích trong top 10 và 424 câu có đích ở hạng 2–10. Trong 424 câu này, P(yes) của ảnh đầu cao hơn đích tốt nhất ở 368 câu, thấp hơn ở 56 câu. Có 266 câu lệch dưới 0,1 theo trị tuyệt đối.

Chỉ 53/424 ảnh đầu có nhãn âm khó, gồm 45 ca đảo thứ tự theo P(yes). 371 ảnh còn lại có thể thiếu nhãn. Không dùng các câu val này để train.

## Cosine trên val

Sau chuẩn hóa lại vector FP16, cosine trung bình giữa WeMM gốc và V2-D là 0,981729 trên val, 0,992503 trên 1.293 câu một ảnh và 0,855081 trên 110 câu hai ảnh. Bảng dùng `wording_*` để cố định cách trình bày trước rerank trên 110 câu MERIT.

| Layout cố định | Cosine giữa gốc và V2-D | Số câu đổi ảnh đầu | Số ảnh chung trung bình trong top 10 | Số câu có hạng 1 đúng, gốc → V2-D |
| --- | ---: | ---: | ---: | ---: |
| A | 0,976518 | 38/110 | 7,85 | 21 → 31 |
| D | 0,949456 | 46/110 | 7,36 | 32 → 48 |

## Kiểm kê train

Lịch V11-C khớp SHA-256 `1415195ce4ecff0cd5816f24a1f2cdd9ec843ceb6e8df4a78ade4e249005b853`. Cache chỉ để tái hiện lịch cũ. Gói mới phải chạy lại kiểm tra tệp và guard.

- Trước lọc có 36.221 câu, 52.070 quan hệ dương, 154.703 quan hệ âm. Có 734.402 điểm 8B trên 19.417 câu. Cả 16.804 câu thiếu điểm đều thuộc CIRR, có `hard_negative_ids` nhưng thiếu âm trong `reviewed_negative_ids` và `qwen32b_negative_ids`.
- Trong 10.493 câu của epoch, 9.282 câu đủ hai nhãn, tạo 98.478 so sánh trong từng câu.
- Lọc chặt giữ đích phát hành và âm đã rà hoặc do 32B đánh dấu qua lọc V11-C, loại câu bị bác đích. Còn **13.820 so sánh trên 3.278 câu**, gồm 2.186 câu nhiều đích và 2.660 câu có âm đã lọc trong top 10 của S1 cũ (có thể khác V2-D).
- Gồm 1.526 CIRR, 640 LaSCo, 545 FashionIQ, 220 OACIRR Fashion, 207 MERIT và 140 M-FashionIQ. Chưa xác minh nguồn từng nhãn để nộp.
- Bỏ riêng hạn ngạch CIRR khi mô phỏng thêm được 8.294 câu, 8.278 đủ hai nhãn, **0** qua lọc chặt. Chưa đo lợi ích KL.

Sau `balance` của V12-D, cả 13.820 cặp có trọng số BCE dương cho hai nhãn. Trong 9.929 cặp cùng danh sách KL, ảnh đúng có logit mục tiêu cao nhất và vượt ảnh âm. 3.891 cặp còn lại chỉ có ảnh đúng trong KL. Đây là mục tiêu train, chưa đo dự đoán. [Đề xuất đổi loss](../research/2026-12-29-wemm-qwen-ranking.md)

## Lệnh đã chạy

Chạy từng khối PowerShell từ thư mục gốc với `artifacts/` và `outputs/` của máy đã chạy.

<details><summary>So sánh và kiểm tra metric</summary>

```powershell
@'
from pathlib import Path
import json, platform, sys
import numpy as np
sys.path.insert(0, "kaggle")
from embed_lora_plan import overall, paired_gain, KS
print(platform.processor(), sys.version, np.__version__)
def folder(name, sub):
    return Path("artifacts/kaggle/cs419-" + name) / "run-v1" / sub
def read(path):
    return json.loads(Path(path).read_bytes())
c = folder("wemm-query-lora-v2c", "wemm_lora_v2c")
d = folder("wemm-query-lora-v2d", "wemm_lora_v2d")
v = folder("wemm-v2d-v12d", "wemm_v2d_v12d")
s = folder("v12d-strength", "v12d_strength")
rows = read("data/cir/val/queries_val.json")
ids = [r["query_id"] for r in rows]
assert len(set(ids)) == len(rows) == 1403
for p in [c/"ranking_lora.json", d/"ranking_lora.json", v/"ranking_lora.json", s/"ranking_s100.json"]:
    assert list(read(p)) == ids, p
group = np.array([":".join(i.split(":")[:2]) if i.startswith("icir:") else r["reference_ids"][0] for i,r in zip(ids, rows)])
n = np.array([len(r["positive_ids"]) for r in rows])
one = np.array([len(r["reference_ids"])==1 for r in rows])
x = np.stack([np.load(p) for p in [
    v/"points/lora.npy", v/"points/base.npy", d/"points/lora.npy",
    d/"strength_keep_1@1.npy", c/"strength_0.5.npy", c/"strength_1.npy",
    s/"points/s100.npy", s/"points/s075.npy", s/"points/s050.npy"]])
print("scores", overall(x).round(6))
for mask in [n>0,one,~one,n==1,n>=2,one & (n>=2)]:
    print(mask.sum(),len(set(group[mask])), overall(x[:,mask]).round(6))
    for a,b in ([(0,1),(0,2),(3,2),(5,4),(4,2),(7,6),(8,6)] if mask.all() else [(0,1),(0,2)]):
        print(a,b,paired_gain(x[a,mask],x[b,mask],4000,42,group[mask]))
rank = read(v/"ranking_lora.json")
pos = [set(r["positive_ids"]) for r in rows]
for k in KS:
    hits = np.array([[int(i in p) for i in rank[q][:k]] for q,p in zip(ids,pos)])
    ap = (hits * hits.cumsum(1) / np.arange(1,k+1)).sum(1)/np.minimum(k,n)
    print(k, round(ap.mean(),6),round((hits.sum(1)/n).mean(),6))
    if k==10:
        wrong = hits[:,0]==0
        print("wrong top with hit", sum(wrong & hits.any(1)))
        for key in ("hard_negative_ids","group_members"):
            print(key, sum(bool(r.get(key)) for r in rows), sum(rank[q][0] in (r.get(key) or []) and w for q,r,w in zip(ids,rows,wrong)))
for q in [ids[i] for i in np.argsort(x[0,:,0]-x[1,:,0])[[0,-1]]]:
    print(q,[next((j for j,t in enumerate(read(p)[q],1) if t in pos[ids.index(q)]),None) for p in [v/"ranking_base.json",v/"ranking_lora.json"]])
'@ | .\.venv\Scripts\python.exe -B -
```
</details>

<details><summary>Chẩn đoán top 10</summary>

```powershell
@'
from pathlib import Path
from collections import Counter
import json
def read(path):
    return json.loads(Path(path).read_bytes())
root = Path("artifacts/kaggle")
rank = read(root/"cs419-wemm-v2d-v12d-rounds/run-v1/wemm_v2d_rounds/ranking_top80.json")
scores = {}
for file in ("cs419-reranker-lora-v12d/run-v1/reranker_v12d/p_yes_v12d.jsonl",
             "cs419-wemm-v2d-v12d/run-v1/wemm_v2d_v12d/scores_v12d/p_yes_new.jsonl"):
    with (root/file).open(encoding="utf-8") as f:
        for q,i,p in map(json.loads,f):
            scores[q,i] = p
stats = Counter()
for r in read("data/cir/val/queries_val.json"):
    q = r["query_id"]
    top = rank[q][:10]
    pos = set(r["positive_ids"])
    if top[0] in pos:
        stats["hit1"] += 1
    elif pos.intersection(top):
        tag = "explicit" if top[0] in (r.get("hard_negative_ids") or []) else "other"
        gap = scores[q,top[0]] - max(scores[q,i] for i in pos.intersection(top))
        stats[tag] += 1
        stats[tag, "p_yes_correct" if gap<0 else "tie" if gap==0 else "p_yes_inverted"] += 1
        stats[tag,"near"] += int(abs(gap)<0.1)
    else:
        stats["miss10"] += 1
print(stats)
'@ | .\.venv\Scripts\python.exe -B -
```
</details>

<details><summary>Kiểm kê dữ liệu đã có</summary>

```powershell
@'
from pathlib import Path
from collections import Counter
import json, sys
sys.path.insert(0, "kaggle")
from src.data.cir_train import load_queries, load_teacher, load_corpus, undisputed, DatasetSplitGuard as Guard
from lora_v11_plan import settings, make_row, pick, digest
def read(path):
    return json.loads(Path(path).read_bytes())
raw = load_queries()
labels = {q["query_id"]:undisputed(q) for q in raw}
teacher = load_teacher()
ids = set(load_corpus()) | {i for r in teacher.values() for i in (*r["scores"],*r["s1_ids"],*r["reference_ids"])}
for keys in (ids, {i.split(":",1)[-1] for i in ids}):
    Guard.assert_no_eval_overlap("CIR train",keys)
print(len(labels),len(teacher),sum(len(r["scores"]) for r in teacher.values()),sum(len(q["positive_ids"]) for q in raw),sum(len(q["hard_negative_ids"]) for q in raw))
print(Counter(q["source"] for q in raw if q["query_id"] not in teacher))
unused = [q for i,q in labels.items() if i not in teacher]
print("no teacher",[(k,sum(bool(q.get(k)) for q in unused)) for k in ("hard_negative_ids","reviewed_negative_ids","qwen32b_negative_ids","mined_negative_ids")])
cfg = settings("v11c")
val = read("data/cir/val/queries_val.json")
held = {i for q in val for i in (*q["reference_ids"],*q["positive_ids"])}
wanted = {i for r in teacher.values() for i in (*r["scores"],*r["s1_ids"],*r["reference_ids"])} | held
wanted |= {i for j,q in labels.items() if j in teacher for i in (*q["positive_ids"],*q["hard_negative_ids"])}
cache = read("outputs/reranker_lora_v11b/photo_sha.json")
first = {}
same = {i:first.setdefault(cache[i][0],i) for i in sorted(wanted & cache.keys())}
content = {same[i] for i in held if i in same}
banned = held | {i for i in wanted if same.get(i,i) in content}
full = {i for i,t in teacher.items() if t["top50"]}
order = read("artifacts/kaggle/cir-reranker-lora/download-v10/cir_reranker_v10/draw_order.json")
seen = {*order["epoch"], *order["probe"]}
rows = {}
for i,t in teacher.items():
    q = labels[i]
    if not t["s1_ids"] or (i not in full and t["source"] in {"CIRR","FashionIQ","M-FashionIQ","MERIT"} and q["original_split"]!="train"):
        continue
    try:
        rows[i] = make_row(t,q,t["s1_ids"],t["scores"],banned,same,cfg)
    except ValueError:
        continue
judged = {i for i in rows if labels[i].get("qwen32b_positive") or labels[i].get("qwen32b_negative_ids")}
epoch, probe = pick(rows,seen,full,cfg,judged)
print(len(epoch),digest(epoch,probe))
assert digest(epoch,probe)==read("outputs/reranker_lora_v11c/packs.json")["schedule"]
def analyse(batch):
    counts = Counter()
    by = Counter()
    for r in batch:
        i = r["query_id"]
        q = labels[i]
        counts["all"]+=1
        if not r["negatives"]:
            continue
        counts["both"]+=1
        counts["cross"]+=len(r["positives"])*len(r["negatives"])
        if q.get("review_rejected_target_ids") or q.get("qwen32b_rejected_target_ids"):
            continue
        neg = {j for j,_ in r["negatives"]} & (set(q.get("reviewed_negative_ids",[])) | set(q.get("qwen32b_negative_ids",[])))
        gt = {j for j,_ in r["positives"]} & set(q["target_hard"])
        if not neg or not gt:
            continue
        counts["strict"]+=1
        by[r["source"]]+=1
        counts["strict_pairs"]+=len(gt)*len(neg)
        counts["strict_multi"]+=int(len(r["positives"])>1)
        counts["strict_s1_top10"]+=int(bool(neg & set(teacher[i]["s1_ids"][:10])))
    print(counts,by)
analyse(epoch)
larger,_ = pick(rows,seen,full, cfg | {"queries":cfg["queries"] | {"cirr":30000}},judged)
used = {r["query_id"] for r in epoch}
analyse([r for r in larger if r["query_id"] not in used])
from lora_v11_plan import balance
stats = Counter()
for row in epoch:
    r = balance(row)
    q = labels[r["query_id"]]
    if q.get("review_rejected_target_ids") or q.get("qwen32b_rejected_target_ids"):
        continue
    neg = {j for j,w in r["negatives"] if w>0} & (set(q.get("reviewed_negative_ids",[])) | set(q.get("qwen32b_negative_ids",[])))
    gt = {j for j,w in r["positives"] if w>0} & set(q["target_hard"])
    listed = dict(r["listwise"])
    for p in gt:
        for m in neg:
            stats["BCE"] += 1
            if p in listed and m in listed:
                stats["KL"] += 1
                stats["ordered"] += int(listed[p]>listed[m])
                stats["top"] += int(listed[p]==max(listed.values()))
            else:
                stats["pos_out"] += int(p not in listed)
                stats["neg_out"] += int(m not in listed)
print(stats)
'@ | .\.venv\Scripts\python.exe -B -
```
</details>

<details><summary>Cosine và giao của hai danh sách top 10 trên val</summary>

```powershell
@'
import json
from pathlib import Path
import numpy as np
d = Path("artifacts/kaggle/cs419-wemm-query-lora-v2d/run-v1/wemm_lora_v2d")
def read(name):
    return json.loads((d / (name+".json")).read_bytes())
def vec(name):
    x = np.load(d / (name+".npy")).astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)
q = json.loads(Path("data/cir/val/queries_val.json").read_bytes())
assert [r["query_id"] for r in q] == list(read("ranking_lora"))
two = np.array([len(r["reference_ids"])==2 for r in q])
cs = (vec("val_queries_base")*vec("val_queries_lora")).sum(1)
print("all, one, two",cs.mean(),cs[~two].mean(),cs[two].mean())
for layout in ["A","D"]:
    a,b = ["wording_"+m+"_"+layout for m in ("base","lora")]
    old,new = read(a),read(b)
    assert list(old)==list(new)==[r["query_id"] for r,t in zip(q,two) if t]
    print(layout,len(old),len(next(iter(old.values()))),(vec(a)*vec(b)).sum(1).mean())
    for k in [1,10,100]:
        keep = [len(set(old[i][:k])&set(new[i][:k])) for i in old]
        print(k,np.mean(keep),sum(n!=k for n in keep))
    for rank in (old,new):
        print("positive at 1",sum(rank[r["query_id"]][0] in r["positive_ids"] for r,t in zip(q,two) if t))
'@ | .\.venv\Scripts\python.exe -B -
```
</details>
