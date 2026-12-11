"""Build selected public pretrained-only T4 notebooks; generated artifacts stay ignored."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
from typing import Any
import zipfile

from build_ensemble_notebooks import cell
from build_next_notebooks import common_setup

ROOT = Path(__file__).resolve().parents[2]


def payload(public_archive: Path, run_mode: str = 'experiment',
            extra_files: list[Path] | None = None, *,
            encode_public_inputs: bool = False) -> tuple[bytes, dict[str, Any]]:
    if run_mode not in {'experiment', 'submission'}:
        raise ValueError('Unknown public run mode')
    digest = hashlib.sha256(public_archive.read_bytes()).hexdigest()
    # This file is the supplied official public package, not a mirror or training input.
    import re
    config = (ROOT / 'configs/kaggle/public_t4x2.yaml').read_text(encoding='utf-8')
    expected = re.search(r'^public_archive_sha256: ([0-9a-f]{64})$', config, re.M).group(1)
    if digest != expected:
        raise ValueError('Public archive differs from the reviewed official package')
    with zipfile.ZipFile(public_archive) as archive:
        public = archive.read('public-inputs.zip')
    files = [p for d in ('src', 'pipeline_lab') for p in (ROOT / d).rglob('*.py')]
    files += [ROOT / n for n in ('scripts/run_public_pretrained.py', 'scripts/benchmark_candidate_pools.py',
        'scripts/teacher_batching.py', 'scripts/check_retrieval_export.py',
        'kaggle/shared/build_public_notebooks.py', 'kaggle/shared/build_next_notebooks.py',
        'kaggle/shared/build_ensemble_notebooks.py',
        'kaggle/shared/public_pretrained_runtime.py', 'kaggle/offline_assets.py',
        'kaggle/teacher_notebook_runtime.py', 'kaggle/process_monitor.py', 'kaggle/teacher-requirements.txt',
        'kaggle/retrieval-extra-requirements.txt', 'kaggle/shared/ensemble-extra-requirements.txt',
        'configs/kaggle/public_t4x2.yaml')]
    blobs = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(set(files + (extra_files or [])))}
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=ROOT, text=True).strip())
    origin = {'git_commit': commit, 'git_dirty': dirty, 'run_mode': run_mode, 'public_archive_sha256': digest,
              'public_inputs_sha256': hashlib.sha256(public).hexdigest(),
              'source_sha256': {n: hashlib.sha256(b).hexdigest() for n, b in blobs.items()}}
    if encode_public_inputs:
        # Dataset importers may recursively unpack ZIPs. Text preserves the original
        # ZIP bytes without exposing another archive to automatic extraction.
        origin.update(public_inputs_member='public_inputs.b64', public_inputs_encoding='base64')
        blobs['public_inputs.b64'] = base64.b64encode(public)
    else:
        blobs['public_inputs.zip'] = public
    blobs['public_origin.json'] = json.dumps(origin, indent=2).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, blob in sorted(blobs.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, blob)
    return stream.getvalue(), origin


def notebook(name: str, content: bytes, origin: dict[str, Any]) -> dict[str, Any]:
    run_mode = origin.get('run_mode', 'experiment')
    budgets = {'bge100': '2.555.148.545', 'bge': '2.555.148.545', 'clipstral': '3.796.768.770', 'siglip2': '3.691.704.243'}
    intro = f'# CIRR public — {name} + Qwen HF — T4x2 Internet ON\n\n'
    intro += ('**Inference model gốc, không train/fine-tune/head/teacher.** Gắn Input `cirr-dataset` đã có. '
              'CSV chính thức nhúng từ `cirr-public-data.zip/public-inputs.zip`; không dùng train-data.zip. '
              'Giữ nguyên input_id/image_id public, chạy toàn4181query/2297ảnh. '
              'Code nhúng, chỉ dependencies/weights tải Internet. Không tự upload Codabench.\n\n')
    intro += f'Ngân sách shared job tối đa **{budgets[name]}param**, đếm lại exact runtime, gồm indexing đã unload. '
    intro += 'FP16; α0,68 cố định. '
    intro += ('**Chỉ BGE100 + Qwen HF, output50.** 418.100cặp chia query rời trên hai GPU; '
              'không chạy thêm BGE50/Clipstral/SigLIP2. Mỗi GPU calibrate4/8/16/32 trong12GiB/free≥2GiB. '
              'Hai T4 giữ bản sao cùng weights Qwen, không gộp VRAM thành một GPU32GB.' if name == 'bge100' else
              'BGE50/BGE100 + Qwen và BGE-only.' if name == 'bge' else
              f'{name}-only, {name}+Qwen, BGE+{name} RRF50/union100 +Qwen.')
    intro += '\n\nLocal CIRR val metrics tính sau inference, ghi riêng, không gọi là điểm Codabench.\n'
    if run_mode == 'experiment':
        intro += ('\n**EXPERIMENT: chỉ inference và chấm local, không cần commit.** '
                  'Giữ source/config/CSV hashes dù workspace có thay đổi chưa commit. '
                  'Không tạo ZIP bài nộp; mọi output valid_for_submission:false.\n')
    elif origin['git_dirty']:
        intro += '\n**PREVIEW: source chưa commit sạch. Runtime dừng trước network/GPU.** Bạn chạy test, commit source đã review, rồi sinh lại notebook từ checkout sạch.\n'
    setup = common_setup(f'public_{name}_t4x2_', 0).replace('QUERY_LIMIT = 0  # T4: 128 pilot, 0 full val. RTX: keep 0.',
                                                        'QUERY_LIMIT = 0  # Public full-phase only; no subset submission.')
    bootstrap = f'''import base64, io
SOURCE_BASE64 = {base64.b64encode(content).decode()!r}
SOURCE_SHA256 = {hashlib.sha256(content).hexdigest()!r}
payload = base64.b64decode(SOURCE_BASE64)
if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
    raise ValueError('Public embedded payload checksum failed')
CODE = RUN_WORK / 'code'
CODE.mkdir()
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for info in archive.infolist():
        (CODE / info.filename).resolve().relative_to(CODE.resolve())
    archive.extractall(CODE)
origin = json.loads((CODE / 'public_origin.json').read_text())
if origin.get('run_mode', 'experiment') == 'submission' and (origin['git_dirty'] or not origin.get('git_commit')):
    raise RuntimeError('Preview only: commit reviewed source and regenerate from a clean checkout before GPU runs')
(LOGS / 'embedded_source.zip').write_bytes(payload)
(LOGS / 'public_origin.json').write_text(json.dumps(origin, indent=2))
print('Public source verified:', SOURCE_SHA256, flush=True)
'''
    run = f'''sys.path.insert(0, str(CODE / 'kaggle'))
from process_monitor import run_monitored
try:
    run_monitored([sys.executable, '-B', '-u', str(CODE / 'kaggle/shared/public_pretrained_runtime.py'),
                   '--work', str(RUN_WORK), '--logs', str(LOGS), '--experiment', {name!r}],
                  dict(os.environ, PYTHONIOENCODING='utf-8'), LOGS / 'bootstrap')
finally:
    print('Complete/partial results archive:', archive_results(), flush=True)
report = json.loads((RUN_WORK / 'results/comparison.json').read_text())
if not report['complete']:
    raise RuntimeError('Incomplete public run; keep logs')
print(json.dumps(report, indent=2), flush=True)
'''
    download = '''from IPython.display import FileLink, display
archive = archive_results()
display(FileLink(str(archive)))
'''
    if run_mode == 'experiment':
        download += '''# Standalone experiment files; no submission ZIP.
for folder in sorted((RUN_WORK / 'results/methods').glob('*')):
    for path in sorted(folder.glob('*')):
        if path.is_file() and path.suffix in {'.csv', '.json'}:
            target = Path('/kaggle/working') / (RUN_ID + '_' + folder.name + '_' + path.name)
            if target.exists() and target.read_bytes() != path.read_bytes():
                raise FileExistsError('Preserve previous experiment files')
            target.write_bytes(path.read_bytes())
            display(FileLink(str(target)))
'''
    else:
        download += '''
# Submit one inner ZIP, not this aggregate experiment archive.
for path in sorted((RUN_WORK / 'results/submissions').glob('*/codabench_submission.zip')):
    target = Path('/kaggle/working') / (RUN_ID + '_' + path.parent.name + '_submission.zip')
    if target.exists() and target.read_bytes() != path.read_bytes():
        raise FileExistsError('Preserve previous public submission ZIP')
    target.write_bytes(path.read_bytes())
    display(FileLink(str(target)))
'''
    cells = [cell('markdown', intro), cell('code', setup), cell('markdown', '## Source và public CSV đã khóa'), cell('code', bootstrap),
             cell('markdown', '## Inference toàn public\nGallery/checksum và forward nhỏ trước job dài. Encode backbone tuần tự rồi unload; '
                  'hai T4 chia query để Qwen chấm union candidate một lần/cặp. Log query/pair/tổng, batch tried/selected, '
                  'ETA/throughput/VRAM trực tiếp và lưu file. OOM chỉ chia batch, không đổi model/prompt/pixel. '
                  'Indexing, calibration, concurrent phase wall và completion span được ghi riêng; không gọi là online serial latency.'),
             cell('code', run), cell('markdown', '## Kết quả thí nghiệm\n'
                  'Mặc định chỉ tải ZIP tổng results/logs, predictions từng method và local_public_metrics.json. '
                  'EXPERIMENT không tạo bài nộp và valid_for_submission:false. '
                  'Submission mode riêng yêu cầu source sạch và preflight; không có auto-upload. '
                  'Codabench score luôn null cho tới khi có điểm thật từ máy chủ.'), cell('code', download)]
    for i, c in enumerate(cells):
        c['id'] = f'public-{name}-{i}'
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                        'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-archive', type=Path, default=ROOT / 'data/cirr-public-data.zip')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/kaggle_public_notebooks')
    parser.add_argument('--run-mode', choices=['experiment', 'submission'], default='experiment')
    parser.add_argument('--experiments', nargs='+', choices=['bge100', 'bge', 'clipstral', 'siglip2'],
                        default=['bge', 'clipstral', 'siglip2'])
    args = parser.parse_args()
    content, origin = payload(args.public_archive, args.run_mode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(args.experiments):
        suffix = '_submission' if args.run_mode == 'submission' else ''
        path = args.output_dir / f'cirr_public_{name}_qwen_t4x2{suffix}.ipynb'
        blob = json.dumps(notebook(name, content, origin), ensure_ascii=False, indent=1).encode()
        if path.exists() and path.read_bytes() != blob:
            backup = path.with_name(path.stem + '_' + hashlib.sha256(path.read_bytes()).hexdigest()[:16] + '.previous.ipynb')
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
        path.write_bytes(blob)
        status = 'EXPERIMENT ' if args.run_mode == 'experiment' else ('PREVIEW ' if origin['git_dirty'] else 'READY_SUBMISSION ')
        print(status + str(path))


if __name__ == '__main__':
    main()
