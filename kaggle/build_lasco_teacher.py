"""Build the private offline LaSCo S1 and 8B notebook from the existing WeMM Quick Save."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kaggle")]

from build_cir_hard_mining import OFFLINE_ENVIRONMENT
from build_cir_s1_mining_notebooks import (
    ACCELERATOR, COMPETITION, DOCKER_IMAGE, INPUT_SLUGS, MODULES, OWNER, SHARED, assemble_notebook, git, throughput_settings,
)
from build_wemm_lasco import INPUTS, RUN
from cir_labels_core import digest, file_hash, write_json
from wemm_data import selection_settings

SLUG = "cs419-lasco-s1-rerank-8b"
ENTRY = OFFLINE_ENVIRONMENT + """
from lasco_teacher import run
run(CONFIG, Path("/kaggle/input"), Path("/kaggle/working/lasco_teacher"))
"""


def build(out: Path = ROOT / "outputs/lasco_teacher") -> Path:
    settings = selection_settings()
    files = (*MODULES, "lora_data.py", "wemm_lasco.py", "lasco_teacher.py")
    modules = {name: (ROOT / "kaggle" / name).read_text(encoding="utf-8") for name in files}
    modules.update({name: (ROOT / name).read_text(encoding="utf-8") for name in SHARED})
    cfg = {**settings["teacher"], "queries": settings["lasco"]["queries"], "gallery": settings["lasco"]["gallery"],
           "throughput": throughput_settings(), "git_commit": git("rev-parse", "HEAD"),
           "git_dirty": bool(git("status", "--porcelain")), "source_snapshot": digest([modules, ENTRY])}
    notebook = assemble_notebook(cfg, modules, "# LaSCo train · S1 top 50 and staged 8B scores\nOffline teachers only.", ENTRY)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    path = out / f"{SLUG}.ipynb"
    write_json(path, notebook)
    write_json(out / "kernel-metadata.json", {
        "id": f"{OWNER}/{SLUG}", "title": "CS419 LaSCo S1 Rerank 8B", "code_file": path.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "machine_shape": ACCELERATOR, "docker_image": DOCKER_IMAGE, "competition_sources": [COMPETITION],
        "kernel_sources": [f"{OWNER}/{name}" for name in (RUN, INPUTS, INPUT_SLUGS["s1"], INPUT_SLUGS["rerank"])],
    })
    return path


if __name__ == "__main__":
    notebook = build()
    print(notebook, file_hash(notebook))
