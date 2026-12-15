"""Fetch versioned ZIPs, replay CPU decisions, and publish the verified research report."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import time
from zipfile import BadZipFile, ZipFile

from build_external_source import DEST, ROOT, read_bundle, require
from cir_labels_core import canonical, digest, read_json, write_json, write_rows
from external_source_conditions import FLAGS, validate, verdict
from external_source_audit import evaluate_all, polarity, zoom

OUTPUT = DEST/"external-cir-labels-32b"


def read_checked(path: Path) -> dict:
    with ZipFile(path) as z:
        checks = dict(line.split("  ",1)[::-1] for line in z.read("checksums.sha256").decode().splitlines())
        require(len(z.namelist())==len(checks)+1 and set(z.namelist())==set(checks)|{"checksums.sha256"},"ZIP inventory")
        data = {}
        for name,h in checks.items():
            value = z.read(name)
            require(sha256(value).hexdigest()==h,name)
            data[name] = [json.loads(x) for x in value.splitlines()] if name.endswith(".jsonl") else json.loads(value)
    return data


def verify(shard: dict) -> dict:
    folder = DEST/shard["id"]
    receipt = read_json(folder/"receipt.json")
    require(all(receipt[k]==v for k,v in shard.items()),"Receipt changed")
    config = read_bundle(folder/read_json(folder/"kernel-metadata.json")["code_file"],shard["sha256"])["config"]
    path = folder/"output/external-source.zip"
    data = read_checked(path)
    m = data["manifest.json"]
    stats = data["runtime_statistics.json"]
    require(digest(config)==m["run_id"]==shard["run_id"] and m["notebook"]==shard["id"]
            and stats["audit"]["components"][0]["parameters"]==33357390064
            and "RTX PRO 6000" in stats["gpu"]["gpu"] and all(m[k] is v for k,v in FLAGS.items()),"Run lock")
    require(data["runtime_config.json"]=={k:v for k,v in config.items() if k not in ("queries","groups","images")}
            and data["shard_manifest.json"]==dict(**m,groups=config["groups"],images=config["images"])
            and data["query_conditions.jsonl"]==list(config["queries"].values()),"Shard lock")
    pairs = {p["pair_id"]:p for g in config["groups"].values() for p in g}
    require(data["direct_cache_audit.jsonl"]==list(pairs.values()) and len(pairs)==m["pairs"]==shard["pairs"],"Cache audit")
    records = {}
    for r in data["checkpoint.jsonl"]:
        pid,stage = r["pair_id"],r["stage"]
        require((pid,stage) not in records and pairs[pid]["query_id"]==r["query_id"]
                and r["edge"]=={"source":672,"checklist":672,"retry":896}[stage],"Invalid call")
        q = config["queries"][r["query_id"]]
        check = validate(q,r["text"],r["finish_reason"])
        require(all(r[k]==v for k,v in check.items()) and
                r["label"]==(verdict(q,check["evidence"])["label"] if check["valid"] else None),"Evidence replay")
        if stage!="source":
            require((pid,"source") in records,"Missing source")
        if stage=="retry":
            require(zoom(q,records[pid,"checklist"]),"Unjustified retry")
        records[pid,stage] = r
    labels,rel = evaluate_all(config,records)
    require(labels==data["final_labels.jsonl"] and rel==data["query_reliability.jsonl"]
            and len(rel)==shard["queries"]==m["queries"],"CPU audit differed")
    require(data["source_id_judgments.jsonl"]==[r for r in records.values() if r["stage"]=="source"]
            and data["checklist_judgments.jsonl"]==[r for r in records.values() if r["stage"]!="source"],"Checkpoint mismatch")
    require(data["unjudged.jsonl"]==[p for p in labels if p["source_id_label"] is None]
            and len(labels)-len(data["unjudged.jsonl"])==m["valid_source"]
            and data["manual_review.jsonl"]==[p for p in labels if p["manual_review"]]
            and data["anchor_conflicts.jsonl"]==[r for r in rel if r["anchor_conflict"]],"Review lists")
    for p in labels:
        require(not p["train_eligible"] and not p["valid_for_submission"] and
                (not p["dataset_label"] or p["proposed_label"]==p["dataset_label"]) and
                (not p["direct_label"] or p["direct_caption_hash"]==digest(config["queries"][p["query_id"]]["modification"])),
                p["pair_id"])
    data["receipt"] = dict(**receipt,zip_sha256=sha256(path.read_bytes()).hexdigest())
    write_json(folder/"verified.json",dict(**data["receipt"],valid_source=m["valid_source"]))
    return data


def rate(n: int, d: int) -> str:
    return f"{n}/{d} ({100*n/d:.2f}%)" if d else "—"


def section(name: str, labels: list, reliability: list, calls: list) -> str:
    keys = {p["query_id"] for p in labels}
    rel = [r for r in reliability if r["query_id"] in keys]
    src = [r for r in calls if r["query_id"] in keys and r["stage"]=="source"]
    counts = Counter(p["proposed_label"] for p in labels)
    lines = [f"## {name}",f"{len(keys)} truy vấn, {len(labels)} cặp. Source-ID hợp lệ {rate(sum(r['valid'] for r in src),len(labels))}."]
    for label in ("positive","negative","hard_negative","uncertain"):
        lines.append(f"- {label} {rate(counts[label],len(labels))}")
    pos,hn = [{r["query_id"] for r in labels if not r["dataset_label"] and r["proposed_label"]==label}
              for label in ("positive","hard_negative")]
    lines.append(f"- Truy vấn thêm dương {len(pos)}, thêm âm khó {len(hn)}, cả hai {len(pos&hn)}")
    for label in ("positive","hard_negative"):
        anchors = [p for p in labels if p["dataset_label"]==label]
        for method in ("source_id_label","visual_label"):
            lines.append(f"- {label} được xác minh theo {method} {rate(sum(polarity(p[method])==polarity(label) for p in anchors),len(anchors))}")
    for group,subset in (("Tất cả",rel),("Nhiều đích",[r for r in rel if r["total_gt_count"]>1])):
        for field in ("any_gt_verified","all_gt_verified"):
            lines.append(f"- {group} {field} {rate(sum(r[field] for r in subset),len(subset))}")
    comparable = [p for p in labels if p["source_id_label"] and p["direct_label"]]
    lines.append(f"- Bất đồng Direct {rate(sum(p['direct_disagreement'] for p in comparable),len(comparable))}")
    for stage,field in (("checklist","checklist_label"),("retry","retry_label")):
        ran = {r["pair_id"] for r in calls if r["stage"]==stage and r["query_id"] in keys}
        solved = [p for p in labels if p["pair_id"] in ran and p["visual_label"]!="uncertain"
                  and p[field]==p["visual_label"] and (p["checklist_label"] in (None,"uncertain") if stage=="retry"
                  else p["source_id_label"] in (None,"uncertain") or p["direct_disagreement"])]
        lines.append(f"- {stage} giải quyết {rate(len(solved),len(ran))}")
    reasons = Counter(v for p in labels if p["proposed_label"]=="uncertain" for v in p["review_reasons"])
    lines.extend([f"- Độ tin cậy {dict(Counter(r['query_reliability'] for r in rel))}",
                  f"- Phạm vi {dict(Counter(p['verification_scope'] for p in labels))}",
                  f"- Cần rà {sum(p['manual_review'] for p in labels)}, trùng pixel {sum(p['duplicate_pixels'] for p in labels)}",
                  f"- Nguyên nhân chưa chắc chắn {reasons.most_common(10)}",
                  f"- Lỗi Source-ID {Counter(e.split(':')[0] for r in src for e in r['errors']).most_common(10)}"])
    for stage in ("source","checklist","retry"):
        selected = [r for r in calls if r["query_id"] in keys and r["stage"]==stage]
        n = len(selected)
        if n:
            sec = sum(r["seconds"] for r in selected)
            lines.append(f"- {stage} {sec:.1f} giây phân bổ theo batch, {sec/n:.3f} giây/cặp, "
                         f"{sum(r['generated_tokens'] for r in selected)/n:.1f} token đầu ra, "
                         f"batch theo cặp {dict(Counter(r['batch_size'] for r in selected))}, "
                         f"lỗi validator {rate(sum(not r['valid'] for r in selected),n)}, "
                         f"bị cắt {rate(sum(r['finish_reason']=='length' for r in selected),n)}")
    return "\n".join(lines)


def merge(results: list[dict], quotas: dict) -> None:
    require(len(results)==7,"Missing output")
    combined = {k:[row for d in results for row in d[k]] for k in results[0] if k.endswith(".jsonl")}
    labels = combined["final_labels.jsonl"]
    rel = combined["query_reliability.jsonl"]
    locked = read_json(DEST/"inputs.json")
    expected = {p["pair_id"]:p for g in locked["groups"].values() for p in g}
    require(len(rel)==len({r["query_id"] for r in rel})==1995 and len(labels)==len(expected)==16887 and
            {p["pair_id"] for p in labels}==expected.keys() and {r["query_id"] for r in rel}==locked["queries"].keys()
            and len({(r["query_id"],r["candidate_id"]) for r in labels})==16887
            and all(all(p[k]==v for k,v in expected[p["pair_id"]].items()) for p in labels)
            and Counter(p["dataset_label"] for p in labels)=={"positive":2090,"hard_negative":450,None:14347},"Global coverage")
    stats = [r["runtime_statistics.json"] for r in results]
    n = len(combined["source_id_judgments.jsonl"])
    good = len(labels)-len(combined["unjudged.jsonl"])
    wall = sum(s["wall_sec"] for s in stats)
    speed = sum(s["times"]["source"] for s in stats)/max(n,1)
    manifest = dict(queries=len(rel),pairs=len(labels),source_attempts=n,valid_source=good,complete=good==len(labels),
                    shards=[d["receipt"] for d in results],mining_sha256=locked["mining_sha256"],**FLAGS)
    write_json(OUTPUT/"manifest.json",manifest)
    write_json(OUTPUT/"runtime_statistics.json",dict(shards=stats,quota_hours_after=quotas,wall_sec=wall,source_sec_per_pair=speed))
    for name in ("shard_manifest.json","runtime_config.json"):
        write_json(OUTPUT/name,[d[name] for d in results])
    for name,values in combined.items():
        write_rows(OUTPUT/name,values)
    report = ["# Đối chiếu Source-ID 32B trên shortlist ngoài",
              f"Đã chấm hợp lệ {good}/{len(labels)} cặp, thử {n} cặp. Tổng thời gian tiến trình GPU {wall/3600:.3f} giờ, chưa tính hàng đợi. "
              f"Source-ID {speed:.3f} giây/cặp, chênh {speed-8.67:+.3f} so với lịch sử và {speed-5.8:+.3f} so với mục tiêu.",
              f"Quota GPU còn lại theo giờ {quotas}. Chỉ nghiên cứu ngoại tuyến. GT và HN chính thức được bảo toàn.",
              "Tỷ lệ nhãn tính trên đề xuất sau bảo toàn. Đối chiếu đích dùng phán quyết mù trước bảo toàn. U là thiếu bằng chứng, N là không thể xác minh, Z là chi tiết nhỏ.",
              section("Tất cả",labels,rel,combined["checkpoint.jsonl"])]
    for source in ("FashionIQ","M-FashionIQ","MERIT"):
        report.append(section(source,[p for p in labels if p["source"]==source],rel,combined["checkpoint.jsonl"]))
    for d,s in zip(results,stats):
        receipt = d["receipt"]
        report.append(section(f'{receipt["id"]} v{receipt["version"]}',d["final_labels.jsonl"],d["query_reliability.jsonl"],d["checkpoint.jsonl"]))
        report.append(f'Tổng {s["wall_sec"]:.1f} s. Thời gian từng bước (s) {s["times"]}. '
                      f'VRAM đỉnh allocated {s["peak_allocated_gib"]:.2f} GiB, reserved {s["peak_reserved_gib"]:.2f} GiB, OOM {s["oom"]}.')
    (OUTPUT/"final_report.md").write_text("\n\n".join(report)+"\n",encoding="utf8")
    files = sorted(p for p in OUTPUT.iterdir() if p.name!="checksums.sha256")
    checks = OUTPUT/"checksums.sha256"
    checks.write_text("".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files),encoding="utf8")
    for line in checks.read_text().splitlines():
        h,name = line.split("  ")
        require(sha256((OUTPUT/name).read_bytes()).hexdigest()==h,name)
    print(canonical(manifest),flush=True)
    log = ROOT/"docs/experiments/2026-12-14-external-source-32b.md"
    if OUTPUT==DEST/"external-cir-labels-32b" and all(r["version"]>0 for r in manifest["shards"]):
        text = log.read_text(encoding="utf8")
        before,begin,rest = text.partition("<!-- wave-result -->")
        old,end,after = rest.partition("<!-- /wave-result -->")
        if begin and end and "TODO" in old:
            link = "../../artifacts/kaggle/external-cir/source32-v1/external-cir-labels-32b/final_report.md"
            summary = (f'Đã kiểm tra 7 ZIP và gộp lúc {datetime.now().astimezone().isoformat(timespec="seconds")}. '
                       f'[Báo cáo chi tiết]({link})\n\n'+report[1]+"\n\n"+report[2]+"\n\n"+report[4])
            log.write_text(before+begin+"\n"+summary+"\n"+end+after,encoding="utf8")


def collect(items: list, envs: dict) -> None:
    from external_source_ops import cli, status, quota
    pending = dict((s["id"],(env,s)) for env,s in items)
    verified = {}
    deadline = time.monotonic()+36*3600
    while pending and time.monotonic()<deadline:
        for ref,(env,shard) in list(pending.items()):
            folder = DEST/ref
            receipt = read_json(folder/"receipt.json")
            version = f'{ref}/{receipt["version"]}'
            out = folder/"output"
            path = out/"external-source.zip"
            if not path.exists():
                state = status(env,version)
                if state in ("ERROR","CANCELLED","CANCELED"):
                    print(version,"requires recovery",flush=True)
                    del pending[ref]
                    continue
                if state!="COMPLETE":
                    continue
                out.mkdir(exist_ok=True)
                cli(env,"kernels","output",version,"-p",str(out),"--file-pattern",r"^external-source\.zip$","--page-size","100",timeout=900)
            if path.exists():
                try:
                    verified[ref] = verify(shard)
                except (BadZipFile,ValueError,KeyError) as exc:
                    print(ref,"integrity error",str(exc)[:200],flush=True)
                    path.rename(path.with_suffix(f".invalid-{time.time_ns()}"))
                    continue
                print(ref,"verified",verified[ref]["manifest.json"],flush=True)
                del pending[ref]
        if pending:
            time.sleep(180)
    require(len(verified)==7,"Incomplete wave")
    hours = {}
    for owner,env in envs.items():
        try:
            hours[owner] = quota(env)
        except (ValueError,StopIteration):
            hours[owner] = None
    merge([verified[s["id"]] for _,s in items],hours)
