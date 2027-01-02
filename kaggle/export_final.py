"""Write a Codabench ZIP with its parameter audit and YAML trace from a finished PinPoint ranking. Reads no label, chooses nothing.

    python -B kaggle/export_final.py outputs/full_rounds/plain/rankings.json plain
    python -B kaggle/export_final.py outputs/full_rounds/vote_NEEDS_TA/rankings.json vote --hold NEEDS_TA
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_pinpoint_reference import DATA, FULL_OUT, gallery_ids
from full_rounds import PARTS, result_name
from lora_data import Row, read, save, sha
from scripts.check_retrieval_export import check_export
from src.data.schemas import QueryPrediction
from src.models.param_auditor import PipelineComplianceAuditor
from src.submission.codabench_exporter import export_codabench_submission, phase_predictions, phase_query_id
from src.submission.config_trace import load_traced_config
from wemm_lora_eval import release_queries
from wemm_lora_plan import settings, total_parameters
from wemm_lora_train import WEMM_CUT

THIRD = ROOT / "artifacts/kaggle/cs419-third-round/run-v1/third_round/pinpoint_DO_NOT_SUBMIT"
OUT, MAIN = ROOT / "outputs/final_export", "configs/wemm_lora_v2d.yaml"
OTHERS = ("configs/wemm_lora.yaml", "configs/wemm_v10.yaml", "configs/shared_qwen_lora_v10_d100.yaml", "configs/reranker_lora_v12d.yaml")


def audit() -> Row:
    """Sizes that the notebooks count on the loaded PyTorch modules and compare with these numbers before they score anything."""
    adapter = settings()["lora"]["parameters"]
    total = total_parameters("lora", settings())
    auditor = PipelineComplianceAuditor()
    for role, name, count, dtype in (("Photo and query embedder", "tencent/WeMM-Embedding-2B", WEMM_CUT, "bfloat16"), ("Query LoRA V2-D", "WeMM query LoRA keep_1@0.5", adapter, "float32"),
                              ("Reranker with LoRA V12-D", "Qwen/Qwen3-VL-Reranker-2B", total - WEMM_CUT - adapter, "bfloat16")):
        auditor.add_audited_component(dict(role=role, model_name=name, license="Apache-2.0", parameters=count, counted_mode="exact_pytorch", dtype=dtype))
    report = auditor.verify_all()
    if report["total_parameters"] != total:
        raise ValueError("Another parameter total")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rankings", type=Path)
    parser.add_argument("name")
    parser.add_argument("--third", action="store_true", help="The rankings come from the 50 + 20 + 20 search")
    parser.add_argument("--smooth", action="store_true", help="The rankings use the locked look-alike support of smooth_fusion.py")
    parser.add_argument("--mirror", action="store_true", help="V12-D also read the best 20 photos mirrored")
    parser.add_argument("--centered", action="store_true", help="The gallery mean is subtracted before every fusion cosine, see centered_fusion.py")
    parser.add_argument("--filled", action="store_true", help="Photos without a V12-D score may enter the list, see filled_fusion.py")
    parser.add_argument("--extra", action="store_true", help="V12-D also read 5 more photos per query")
    parser.add_argument("--hold", help="Reason that keeps the ZIP marked DO_NOT_SUBMIT")
    parser.add_argument("--note", help="Open question to store beside the ZIP")
    a = parser.parse_args()
    rows, ranks = release_queries(DATA / "pinpoint_licensed.parquet"), read(a.rankings)
    refs = {r["query_id"]: set(r["reference_ids"]) for r in rows}
    if set(ranks) != set(refs) or any(len(v) != 50 or set(v) & refs[q] for q, v in ranks.items()):
        raise ValueError("Incomplete rankings")
    runs = [read(FULL_OUT / result_name(n)) for n in range(1, PARTS + 1)]
    if any(r["fallback_mode"] or r["labels_read"] or not r["complete"] or r["parameters"] != total_parameters("lora", settings()) for r in runs):
        raise ValueError("Invalid source runs")
    search = runs[0]["plan"]
    if a.third:
        run = read(THIRD / "run.json")
        if not run["complete"] or run["labels_read"] or run["fallback_mode"] or run["parameters"] != runs[0]["parameters"] or run["scores_sha256"] != sha(THIRD / "p_yes_third.jsonl"):
            raise ValueError("Invalid third search")
        search = search | dict(third=run["new"])
    if a.smooth:
        setting = ROOT / "outputs/smooth_fusion/lock.json"
        if read(setting)["locked"] is not True:
            raise ValueError("Smoothing is not locked")
        search = search | dict(smooth={k: read(setting)[k] for k in ("width", "share")}, smooth_lock_sha256=sha(setting))
    if a.mirror:
        setting = ROOT / "outputs/mirror/lock.json"
        if read(setting)["rankings_sha256"].get(a.rankings.name.removesuffix("_DO_NOT_SUBMIT.json")) != sha(a.rankings):
            raise ValueError("Other mirror rankings")
        search = search | dict(mirror={k: read(setting)[k] for k in ("mix", "photos", "queries")}, mirror_lock_sha256=sha(setting))
    if a.centered:
        setting = ROOT / "outputs/centered_fusion/lock.json"
        if read(setting)["rankings"].get(a.rankings.name.removesuffix("_DO_NOT_SUBMIT.json").removeprefix("centered_")) != sha(a.rankings):
            raise ValueError("Other centered rankings")
        search = search | dict(centered={k: read(setting)[k] for k in ("centering", "width", "share", "weight", "chosen_on")}, centered_lock_sha256=sha(setting))
    if a.filled:
        setting = ROOT / "outputs/filled_fusion/lock.json"
        if read(setting)["rankings"].get(a.rankings.name.removesuffix("_DO_NOT_SUBMIT.json").removeprefix("filled_")) != sha(a.rankings):
            raise ValueError("Other filled rankings")
        base = read(ROOT / "outputs/centered_fusion/lock.json")
        search = search | dict(centered={k: base[k] for k in ("centering", "width", "share", "weight", "chosen_on")},
                               filled={k: read(setting)[k] for k in ("floor", "trust", "pull", "new", "chosen_on")}, filled_lock_sha256=sha(setting))
    if a.extra:
        setting = ROOT / "outputs/extra_fusion/lock.json"
        if read(setting)["rankings"].get(a.rankings.name.removesuffix("_DO_NOT_SUBMIT.json").removeprefix("extra_")) != sha(a.rankings):
            raise ValueError("Other extra rankings")
        base = read(ROOT / "outputs/centered_fusion/lock.json")
        search = search | dict(centered={k: base[k] for k in ("centering", "width", "share", "weight", "chosen_on")},
                               filled={k: read(setting)[k] for k in ("floor", "trust", "pull", "new")}, extra=read(setting)["extra"], extra_lock_sha256=sha(setting))
    sizes, folder = audit(), OUT / a.name
    if folder.exists():
        raise SystemExit(f"{folder} exists. Exports are never overwritten")
    ids = [phase_query_id(q, "pinpoint") for q in refs]
    made = export_codabench_submission(phase_predictions([QueryPrediction(q, ranks[q]) for q in refs], "pinpoint"), folder, ids, do_not_submit=a.hold)
    _, trace = load_traced_config(MAIN, root=ROOT)
    diagnostics = dict(model_mode=dict(valid_for_submission=a.hold is None, fallback_mode=False), compliance_audit=sizes,
                       run_config=trace | dict(other_configs=[load_traced_config(p, root=ROOT)[1] for p in OTHERS], search=search,
                                               rankings=str(a.rankings), rankings_sha256=sha(a.rankings)),
                       phase_ids_verified=True, hold=a.hold, open_questions=["Packing of the Private Test phase", "AI-assisted training sentences and labels (ADR 0031)"]
                       + [x for x in (a.hold, a.note) if x])
    save(folder / "pipeline_diagnostics.json", diagnostics)
    if a.hold is None:
        print("preflight", check_export(Path(made["zip"]), diagnostics, ids, gallery_ids()))
    print(json.dumps(dict(zip=made["zip"], sha256=sha(Path(made["zip"])), mb=round(Path(made["zip"]).stat().st_size / 1e6, 2)), indent=1))


if __name__ == "__main__":
    main()
