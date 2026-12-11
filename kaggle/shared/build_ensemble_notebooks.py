"""Generate two distinct entry notebooks; online embeds current source, never a stale branch."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
from typing import Any
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def source_files() -> list[Path]:
    files = [p for directory in ('src', 'pipeline_lab') for p in (ROOT / directory).rglob('*.py')]
    files += list((ROOT / 'configs/kaggle').glob('*.yaml'))
    files += [ROOT / 'scripts/teacher_batching.py']
    files += [ROOT / 'kaggle' / name for name in (
        'offline_assets.py', 'process_monitor.py', 'teacher_notebook_runtime.py',
        'retrieval_notebook_runtime.py', 'teacher-requirements.txt', 'retrieval-extra-requirements.txt',
        'shared/ensemble_runtime.py', 'shared/ensemble-extra-requirements.txt')]
    return sorted(set(files))


def source_archive(extra_files: list[Path] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(source_files() + (extra_files or []))):
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), (2026, 12, 10, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return buffer.getvalue()


def cell(kind: str, source: str) -> dict[str, Any]:
    result: dict[str, Any] = {'cell_type': kind, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def notebook(online: bool) -> dict[str, Any]:
    mode = 'online' if online else 'offline'
    title = 'T4 x2 — Internet ON' if online else 'RTX PRO6000 96GB — Internet OFF'
    intro = ('Code hiện tại được nhúng và kiểm SHA256 trong notebook: không clone branch, không cần code Dataset. '
             'Tự tải CIRR mirror anhngzv/cirr-cir và ba snapshot model đã pin từ HF; '
             'không gọi API AI. Cần Internet ON và quyền tải Dataset công khai. '
             'Mặc định pilot128 query; đổi QUERY_LIMIT=0 trước run mới để chạy full4181. '
             'FP16 cho T4, rerank hai nhánh đồng thời: GPU0 đối chứng, GPU1 ensemble. '
             'Không hứa parity với BF16 hoặc tốc độ gấp đôi. '
             'Nếu nguồn tải yêu cầu đăng nhập, dừng với log; có thể Add Input Dataset công khai, không cần upload dữ liệu riêng.'
             if online else
             'Chọn RTX PRO6000 96GB và Internet OFF. Gắn 5 Dataset: cirr-code mới, cirr-dataset, '
             'teacher-deps, cirr-runtime cũ, cirr-ensemble-extra mới (Clipstral + OpenCV Linux wheels). '
             'Thiếu Input sẽ dừng; không tải ngầm. BF16, full4181 query/2297ảnh. '
             'Hai nhánh chạy tuần tự để đo riêng; không dùng teacher32B. '
             'Gói cũ kaggle_vllm_pilot_v1 không dùng cho notebook này.')
    setup = '''from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, sys, zipfile
RUN_ID = 'ensemble_MODE_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
RUN_WORK = Path('/tmp/cirr_ensemble') / RUN_ID
LOGS = Path('/kaggle/working') / RUN_ID / 'logs'
RUN_WORK.mkdir(parents=True, exist_ok=False)
LOGS.mkdir(parents=True, exist_ok=False)
os.environ['HF_HOME'] = str(Path('/tmp/cirr_ensemble/hf_cache'))
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
QUERY_LIMIT = LIMIT
EXPERIMENT = 'top50'  # Or 'candidate-pools': four candidate arms with shared HF scores.
POOL_QUERY_LIMIT = 128  # 0 = full val; start with the pilot on the new method.
print('Run:', RUN_ID, 'query_limit:', QUERY_LIMIT, flush=True)
def archive_results():
    archive = Path('/kaggle/working') / (RUN_ID + '_results.zip')
    temporary = archive.with_suffix('.zip.part')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as stream:
        for root in (RUN_WORK / 'results', LOGS):
            for path in sorted(root.rglob('*')):
                if path.is_file():
                    stream.write(path, root.name + '/' + path.relative_to(root).as_posix())
        config = RUN_WORK / 'experiment.yaml'
        if config.exists():
            stream.write(config, 'experiment.yaml')
    temporary.replace(archive)
    return archive
'''.replace('MODE', mode).replace('LIMIT\n', ('128' if online else '0') + '\n')
    # Keep the setting name QUERY_LIMIT intact when substituting the literal.
    if online:
        payload = source_archive()
        encoded = base64.b64encode(payload).decode('ascii')
        bootstrap = f'''import base64, io
SOURCE_SHA256 = {hashlib.sha256(payload).hexdigest()!r}
SOURCE_BASE64 = {encoded!r}
payload = base64.b64decode(SOURCE_BASE64)
if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
    raise ValueError('Embedded source checksum failed')
CODE = RUN_WORK / 'code'
CODE.mkdir()
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for info in archive.infolist():
        (CODE / info.filename).resolve().relative_to(CODE.resolve())
    archive.extractall(CODE)
(LOGS / 'embedded_source_sha256.txt').write_text(SOURCE_SHA256)
(LOGS / 'embedded_source.zip').write_bytes(payload)
print('Embedded current source verified:', SOURCE_SHA256, flush=True)
'''
    else:
        bootstrap = (ROOT / 'kaggle/offline_assets.py').read_text(encoding='utf-8').replace(
            'from __future__ import annotations\n', '') + '''
CODE = locate_component(Path('/kaggle/input'), RUN_WORK, 'cirr-code')
verify_component(CODE, 'cirr-code')
if not (CODE / 'kaggle/shared/ensemble_runtime.py').is_file():
    raise RuntimeError('Attach the NEW ensemble cirr-code bundle')
if EXPERIMENT == 'candidate-pools' and not (CODE / 'scripts/benchmark_candidate_pools.py').is_file():
    raise RuntimeError('Candidate-pool pilot requires the NEW v3 code Dataset; reuse data/weights/deps')
'''
    bootstrap = 'try:\n' + textwrap.indent(bootstrap, '    ') + '''
except BaseException:
    import traceback
    (LOGS / 'bootstrap_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    print('Bootstrap failed; recover logs:', archive_results(), flush=True)
    raise
'''
    run = f'''sys.path.insert(0, str(CODE / 'kaggle'))
from process_monitor import run_monitored
env = dict(os.environ, PYTHONIOENCODING='utf-8')
try:
    run_monitored([sys.executable, '-B', '-u', str(CODE / 'kaggle/shared/ensemble_runtime.py'),
                   '--mode', {mode!r}, '--work', str(RUN_WORK), '--logs', str(LOGS),
                   '--query-limit', str(POOL_QUERY_LIMIT if EXPERIMENT == 'candidate-pools' else QUERY_LIMIT),
                   '--experiment', EXPERIMENT], env, LOGS / 'bootstrap')
finally:
    archive = archive_results()
    print('Partial or complete results + logs:', archive, flush=True)
comparison = json.loads((RUN_WORK / 'results/comparison.json').read_text())
if not comparison['complete']:
    raise RuntimeError('Incomplete experiment; download logs')
print(json.dumps(comparison, indent=2), flush=True)
'''
    download = '''# Also run this cell manually after failure/interruption to recover logs.
archive = archive_results()
from IPython.display import FileLink, display
display(FileLink(str(archive)))
'''
    cells = [cell('markdown', '# BGE + Clipstral + Qwen HF — ' + title + '\n\n' + intro + '\n\n'
        '**Phép so:** BGE Top50 + Qwen so với RRF(BGE Top50, Clipstral Top50) cắt Top50 + cùng Qwen. '
        'Cùng query/gallery, loại reference; cả hai chấm đủ50cặp/query, fusion0,32minmax(stage1)+0,68Pyes. '
        'Ngân sách2.555.148.545/3.796.768.770param gồm indexing. '
        'Không head/gate/teacher/train/PinPoint; không export submission. '
        'RRF và cosine có thang điểm khác nhau: đây là so cả pipeline với fusion cố định, chưa tách ảnh hưởng calibration.\n\n'
        '**Thử nghiệm bổ sung:** đổi EXPERIMENT thành `candidate-pools` ở cell thiết lập. '
        'Pilot128query với BGE50/RRF50/BGE100/union100; mỗi cặp query-candidate chấm HF một lần, '
        'sau đó replay α0/0,5/0,68/1 trên CPU, output tối đa50. Dùng code Dataset v3 mới, '
        'không tải thêm weights; giữ nguyên các Dataset data/deps/runtime/Clipstral. '
        'POOL_QUERY_LIMIT=0 cho fullval sau reviewpilot. Chưa có số đo GPU cho nhánh này.\n'),
        cell('code', setup), cell('markdown', '## Chuẩn bị code\n' +
            ('Snapshot source nhúng gồm thay đổi chưa commit; không cần push GitHub.\n' if online else
             'Kiểm manifest/checksum code Dataset; các ZIP lịch sử được giữ nguyên.\n')),
        cell('code', bootstrap), cell('markdown', '## Chạy có log trực tiếp\n'
            'Bootstrap/import/CUDA preflight; forward ảnh và query trước gallery; forward Qwen trước rerank. '
            'Theo dõi gallery duy nhất, queries, pairs, image_occurrences, calibration tried/selected, '
            'batch/OOM, tốc độ/ETA và VRAM. Subprocess tee ra cell + file, heartbeat15s. '
            'OOM rerank chỉ chia batch; batch1 lỗi phải dừng. '
            'Indexing/calibration tách inference; completion span không phải latency online serial. '
            'Nếu gallery OOM, tải log rồi giảm image_batch_size trong config cho một run mới. '
            'Chưa hỗ trợ resume. Chưa đo GPU thật cho notebook mới này.\n'),
        cell('code', run), cell('markdown', '## Tải kết quả\n'
            'ZIP chứa config, selection, provenance, source snapshot, scores, predictions, metric, profiling và log; '
            'không chứa weights/ảnh. Giữ ZIP kể cả run lỗi. Tất cả valid_for_submission:false.\n'),
        cell('code', download)]
    for index, item in enumerate(cells):
        item['id'] = f'ensemble-{mode}-{index}'
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                        'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}


def main() -> None:
    # The online ensemble is historical; T4 now runs native-residual DAG training.
    for online, directory in ((False, 'rtx6000_offline'),):
        path = ROOT / 'outputs/legacy_notebooks' / directory / 'cirr_bge_clipstral_qwen_hf.ipynb'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(notebook(online), ensure_ascii=False, indent=1), encoding='utf-8')
        print(path)


if __name__ == '__main__':
    main()
