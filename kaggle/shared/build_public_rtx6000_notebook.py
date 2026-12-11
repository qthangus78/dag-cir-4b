"""Build an offline public submission notebook and optionally its clean source Input."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any
import zipfile

from build_ensemble_notebooks import cell
from build_next_notebooks import common_setup
from build_public_notebooks import payload

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'outputs/public_rtx6000_submission'


def source_payload(public_archive: Path) -> tuple[bytes, dict[str, Any]]:
    extras = [ROOT / n for n in ('kaggle/shared/public_rtx6000_runtime.py',
        'kaggle/shared/build_public_rtx6000_notebook.py', 'kaggle/retrieval_notebook_runtime.py',
        'configs/kaggle/public_bge100_rtx6000.yaml')]
    return payload(public_archive, 'submission', extras, encode_public_inputs=True)


def notebook(origin: dict[str, Any]) -> dict[str, Any]:
    origin_hash = hashlib.sha256(json.dumps(origin, indent=2).encode()).hexdigest()
    bootstrap = (ROOT / 'kaggle/offline_assets.py').read_text(encoding='utf-8').replace(
        'from __future__ import annotations\n', '')
    bootstrap += '''
CODE = locate_component(Path('/kaggle/input'), RUN_WORK, 'cirr-code')
verify_component(CODE, 'cirr-code')
'''
    bootstrap += f'''
origin_file = CODE / 'public_origin.json'
if not origin_file.is_file() or hashlib.sha256(origin_file.read_bytes()).hexdigest() != {origin_hash!r}:
    raise RuntimeError('Attach the public RTX code Dataset produced with THIS notebook; old validation code is incompatible')
origin = json.loads(origin_file.read_text(encoding='utf-8'))
if origin.get('run_mode') != 'submission' or origin.get('git_dirty') is not False or not origin.get('git_commit'):
    raise RuntimeError('PREVIEW: review/test/commit source, then package clean source before using GPU')
'''
    run = '''sys.path.insert(0, str(CODE / 'kaggle'))
from process_monitor import run_monitored
try:
    run_monitored([sys.executable, '-B', '-u', str(CODE / 'kaggle/shared/public_rtx6000_runtime.py'),
                   '--work', str(RUN_WORK), '--logs', str(LOGS)],
                  dict(os.environ, PYTHONIOENCODING='utf-8'), LOGS / 'bootstrap')
finally:
    print('Complete/partial results ZIP:', archive_results(), flush=True)
report = json.loads((RUN_WORK / 'results/comparison.json').read_text(encoding='utf-8'))
if not report.get('complete') or not report['model_mode']['valid_for_submission']:
    raise RuntimeError('Incomplete or non-submission run; keep all logs')
print(json.dumps(report, indent=2), flush=True)
'''
    download = '''from IPython.display import FileLink, display
display(FileLink(str(archive_results())))
for path in sorted((RUN_WORK / 'results/submissions').glob('*/codabench_submission.zip')):
    target = Path('/kaggle/working') / (RUN_ID + '_' + path.parent.name + '_submission.zip')
    if target.exists() and target.read_bytes() != path.read_bytes():
        raise FileExistsError('Preserve previous submission ZIP')
    target.write_bytes(path.read_bytes())
    display(FileLink(str(target)))
'''
    title = '# RTX PRO6000 OFF Internet — BGE100 + Qwen HF public submission\n\n'
    if origin['git_dirty']:
        title += '**PREVIEW: source chưa commit sạch. Chưa chạy GPU; tạo lại bằng Stage Package sau commit.**\n\n'
    title += ('Gắn4Input: public code mới, cirr-dataset, teacher-deps, cirr-runtime cũ. '
              'Internet **OFF**. Không cần Clipstral, không tải package/weights online, không vLLM. '
              'CSV official public-inputs.zip được bọc base64 trong code Dataset để Kaggle không tự giải nén ZIP lồng. '
              'Giải mã/kiểm SHA256 ở thư mục working; gallery từ CIRR Input, không train/PinPoint.\n\n'
              'Full4181query/2297ảnh, BF16, BGE Top100 → Qwen HF → '
              '0,32minmax(cosine)+0,68Pyes → output50. Ngân sách2.555.148.545param gồm indexing. '
              'Không dùng lại prediction validation RTX cũ để nộp; inference mới trên đúng ID public.\n')
    setup = common_setup('public_bge100_rtx6000_', 0) + "EXPERIMENT = 'public-bge100'\n"
    cells = [cell('markdown', title), cell('code', setup), cell('markdown', '## Code Input đã khóa với notebook'),
        cell('code', bootstrap), cell('markdown', '## Chạy với policy96GB\n'
            'BGE gallerybatch128 rồi unload; một Qwen giữ trong GPU0, chấm mixed-query418.100cặp. '
            'Batch512 đã hoàn tất lượt RTX trước ở27,78cặp/s; probe128/256/512/768/1024 chọn throughput đo '
            'cao nhất trong allocated≤86GiB/free≥6GiB. 768/1024 là probe mới, chưa hứa nhanh hơn. '
            'Probe lấy cặp trải đều toàn bộ public theo vị trí, không dùng nhãn; inference giữ nguyên thứ tự. '
            'OOM probe dừng tăng batch, chọn size hợp lệ đã đo; OOM inference chỉ chia batch. '
            'Không đổi prompt/pixel/resolution/model để lấp VRAM. '
            'Forward nhỏ/import/CUDA trước job dài; log calibration thử/chọn, query/pair/image occurrences, '
            'batch/tốc độ/ETA và allocated/reserved/free trực tiếp + file. '
            'Indexing/load/warmup/calibration tách inference; completion span không là online serial latency.'),
        cell('code', run), cell('markdown', '## ZIP bài nộp và log\n'
            'Tải **ZIP submission riêng**, bên trong chỉ submission.csv, không phải ZIP tổng results. '
            'Export kiểm phase4181ID nguyên văn,50IDunique/gallery/no-reference, exact audit≤4B, '
            'roundtripCSV và preflight. Giữ diagnostics/source/hashes/ZIP tổng để review. '
            'Notebook không tự upload; nhóm trưởng kiểm phase đang mở trước Codabench. '
            'Local metrics sau inference không phải điểm máy chủ, codabench_score=null.'), cell('code', download)]
    for i, c in enumerate(cells):
        c['id'] = f'public-rtx-{i}'
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                        'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}


def write_notebook(path: Path, value: dict[str, Any]) -> None:
    rendered = json.dumps(value, ensure_ascii=False, indent=1).encode()
    if path.exists() and path.read_bytes() != rendered:
        backup = path.with_name(path.stem + '_' + hashlib.sha256(path.read_bytes()).hexdigest()[:16] + '.previous.ipynb')
        if backup.exists() and backup.read_bytes() != path.read_bytes():
            raise FileExistsError('Notebook backup collision')
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
    path.write_bytes(rendered)


def package_source(blob: bytes, origin: dict[str, Any], path: Path) -> None:
    if origin.get('git_dirty') is not False or not origin.get('git_commit'):
        raise RuntimeError('Review/commit source before packaging a submission run')
    if path.exists():
        raise FileExistsError('Choose a fresh package output; preserve previous upload ZIP')
    with zipfile.ZipFile(io.BytesIO(blob)) as source:
        blobs = {n: source.read(n) for n in source.namelist()}
    manifest = {'format_version': 2, 'kind': 'cirr-code', 'purpose': 'public_bge100_rtx6000_submission',
                'git_commit': origin['git_commit'], 'files': {n: {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
                for n, b in blobs.items()}}
    blobs['component_manifest.json'] = json.dumps(manifest, indent=2).encode()
    temporary = path.with_suffix('.zip.part')
    with zipfile.ZipFile(temporary, 'x', zipfile.ZIP_DEFLATED) as stream:
        for name, data in sorted(blobs.items()):
            stream.writestr(name, data)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-archive', type=Path, default=ROOT / 'data/cirr-public-data.zip')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--package', action='store_true')
    args = parser.parse_args()
    content, origin = source_payload(args.public_archive)
    if args.package and origin['git_dirty']:
        raise RuntimeError('Dirty source: review/test/commit before Stage Package; no upload bundle created')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.package:
        package_source(content, origin, args.output_dir / 'cirr_code.zip')
    path = args.output_dir / 'cirr_public_bge100_qwen_rtx6000_submission.ipynb'
    write_notebook(path, notebook(origin))
    print(('PREVIEW ' if origin['git_dirty'] else 'READY_SUBMISSION ') + str(path))
    if args.package:
        print('Upload new code Dataset:', args.output_dir / 'cirr_code.zip')


if __name__ == '__main__':
    main()
