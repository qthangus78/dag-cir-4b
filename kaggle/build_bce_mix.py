"""Package the four fixed-budget BCE runs for offline training."""

from __future__ import annotations

from build_cirr_merit_compare import SETUP
from build_pinpoint_shared_qwen import ACCELERATOR, COMPETITION, OWNER, write_notebook
from build_shared_qwen_notebook import bootstrap, source_bundle
from cir_notebook import DOCKER_IMAGE, ROOT

SLUG = "cs419-bce-cirr-mix"

RUN = """train_zip, = INPUT.rglob("CS419_CIR_train.zip")
with train_zip.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == '930ef98017a1f0f28d40f7262ee266f03321d5f3859b9e6f6e91d4f32b8dd68f'
os.environ['PYTHONPATH'] = os.pathsep.join([str(CODE), str(libs), os.environ.get('PYTHONPATH', '')])
summary = dict(source=SOURCE_SHA, commit=GIT_COMMIT, dirty=GIT_DIRTY, runs={})
for percent in (0, 5, 10, 20):
    dest = Path('/kaggle/working') / f'bce_mix_{percent}'
    subprocess.run([sys.executable, '-u', str(CODE / 'scripts/train_merit_lora.py'),
                    '--loss', 'bce', '--epochs', '3', '--cirr-percent', str(percent),
                    '--archive', str(train_zip), '--output', str(dest)], check=True)
    record = json.loads((dest / 'run.json').read_text())
    assert record['train'] == 1564 and record['cirr_train'] == round(1564 * percent / 100)
    assert record['dev'] == 174 and len(record['history']) == 3
    summary['runs'][percent] = record['history']
    Path('/kaggle/working/mixture.json').write_text(json.dumps(summary, indent=2))
"""


def main() -> None:
    payload, digest = source_bundle(tuple(ROOT / name for name in (
        "scripts/train_merit_lora.py", "src/training/__init__.py", "src/training/merit_lora.py",
        "configs/merit_pairwise_lora.yaml")))
    write_notebook(ROOT / "outputs/bce_mix" / SLUG, OWNER, SLUG, "CS419 BCE CIRR Mix", [
        ("code", "setup", SETUP), ("code", "source", bootstrap(payload, digest)), ("code", "train", RUN),
    ], enable_gpu=True, enable_internet=False, machine_shape=ACCELERATOR, docker_image=DOCKER_IMAGE,
        competition_sources=[COMPETITION], dataset_sources=[],
        kernel_sources=[f"{OWNER}/cs419-shared-qwen-inputs", f"{OWNER}/cs419-merit-offline-inputs"])
    print(digest)


if __name__ == "__main__":
    main()
