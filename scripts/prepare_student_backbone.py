"""Package the verified existing BGE snapshot alone; no teacher/reranker/wheel duplication."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
from package_kaggle_components import file_hash, finish_component


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root",type=Path,default=ROOT/"outputs/kaggle_components/cirr_runtime")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"outputs/kaggle_student_assets")
    args=parser.parse_args()
    source_manifest=args.runtime_root/"component_manifest.json"
    source=json.loads(source_manifest.read_text(encoding="utf-8"))["models"]["bge"]
    if source["repo"]!="BAAI/BGE-VL-large" or source["revision"]!="40fb48217f521df22a2a5bf15edd52ed1146ef05":
        raise ValueError("Unexpected existing BGE snapshot")
    folder=args.output_dir/"student_backbone"
    if folder.exists() or folder.with_suffix(".zip").exists():
        raise FileExistsError("Choose a fresh output directory")
    # Verify all files before creating the new upload.
    for name,sha in source["files"].items():
        path=(args.runtime_root/"models/bge"/name).resolve()
        path.relative_to((args.runtime_root/"models/bge").resolve())
        if file_hash(path)!=sha: raise ValueError(f"BGE source changed: {name}")
    model=folder/"model"
    model.mkdir(parents=True)
    for name in source["files"]: shutil.copyfile(args.runtime_root/"models/bge"/name,model/name)
    snapshot={"model":source["repo"],"revision":source["revision"],"license":"MIT","files":source["files"],
              "provenance":"Verified against existing CIRR runtime component manifest",
              "source_manifest_sha256":file_hash(source_manifest)}
    (model/"student_snapshot.json").write_text(json.dumps(snapshot,indent=2)+"\n",encoding="utf-8")
    finish_component(folder,"student-backbone",{"model":source["repo"],"revision":source["revision"],"license":"MIT"})


if __name__=="__main__": main()
