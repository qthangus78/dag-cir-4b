"""Build the self-contained online T4x2 native-residual DAG experiment notebook."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from build_ensemble_notebooks import cell, notebook as ensemble_notebook, source_archive

ROOT = Path(__file__).resolve().parents[2]


def payload() -> bytes:
    return source_archive([ROOT / 'scripts/run_native_residual_ablation.py',
                           ROOT / 'kaggle/shared/native_residual_runtime.py',
                           ROOT / 'configs/audits/cirr_train_group_audit_v1.json'])


def notebook() -> dict[str, Any]:
    # Reuse only standard-library setup/archive recovery, never the ensemble execution cell.
    setup = ''.join(ensemble_notebook(False)['cells'][1]['source'])
    setup = setup.replace("'ensemble_offline_'", "'native_residual_t4x2_'")
    setup = setup.replace('QUERY_LIMIT = 0\n', '')
    setup = '\n'.join(line for line in setup.split('\n')
                      if not line.startswith(('EXPERIMENT =', 'POOL_QUERY_LIMIT =')))
    setup = setup.replace("print('Run:', RUN_ID, 'query_limit:', QUERY_LIMIT, flush=True)",
                          "print('Run:', RUN_ID, '3 paired seeds; 8 fixed epochs; full CIRR val', flush=True)")
    content = payload()
    bootstrap = f'''import base64, io
SOURCE_SHA256 = {hashlib.sha256(content).hexdigest()!r}
SOURCE_BASE64 = {base64.b64encode(content).decode('ascii')!r}
try:
    payload = base64.b64decode(SOURCE_BASE64)
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError('Embedded source checksum mismatch')
    CODE = RUN_WORK / 'code'
    CODE.mkdir()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for info in archive.infolist():
            (CODE / info.filename).resolve().relative_to(CODE.resolve())
        archive.extractall(CODE)
    (LOGS / 'embedded_source.zip').write_bytes(payload)
    (LOGS / 'embedded_source_sha256.txt').write_text(SOURCE_SHA256)
    print('Current code snapshot verified:', SOURCE_SHA256, flush=True)
except BaseException:
    import traceback
    (LOGS / 'bootstrap_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    print('Download bootstrap logs:', archive_results(), flush=True)
    raise
'''
    run = '''sys.path.insert(0, str(CODE / 'kaggle'))
from process_monitor import run_monitored
try:
    run_monitored([sys.executable, '-B', '-u', str(CODE / 'kaggle/shared/native_residual_runtime.py'),
                   '--work', str(RUN_WORK), '--logs', str(LOGS)],
                  dict(os.environ, PYTHONIOENCODING='utf-8'), LOGS / 'bootstrap')
finally:
    print('Complete/partial experiment ZIP:', archive_results(), flush=True)
report = json.loads((RUN_WORK / 'results/comparison.json').read_text(encoding='utf-8'))
if not report['complete']:
    raise RuntimeError('Incomplete experiment; download logs, do not claim full results')
print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
'''
    cells = [
        cell('markdown', '# T4 x2 online — BGE native + native-preserving DAG\n\n'
             '**Pipeline khác RTX6000 ensemble.** CIRR train → BGE frozen FP16 cache → '
             'DAG head residual khởi tạo zero → train FP32 → full CIRR val stage1. '
             'Không teacher, Clipstral, Qwen reranker, vLLM, PinPoint hoặc submission.\n\n'
             'Chọn T4 x2, Internet ON. Không upload code/data/weights Dataset riêng: source hiện tại '
             'được nhúng có SHA256, tải mirror CIRR công khai và đúng revision BGE. '
             'Kaggle có thể tự gắn nguồn công khai vào Input; quyền tải vẫn phải hợp lệ.\n\n'
             '**Đối chứng:** BGE native; **GPU0:** residual DAG λ=0; '
             '**GPU1:** cùng kiến trúc/init nhưng regularization về native λ=1. '
             '3 paired seeds42/43/44,8epoch cuối cố định; không chọn best epoch/seed. '
             'Headzero projection phải giữ native ngay từ khởi tạo, kiểm trên cả train/val. '
             'Giữ audit reserve và loại nhóm train trùng byte val. '
             'Backbone427.616.513 + head11.019.776 = **438.636.289param/pipeline**. '
             'Không tự promote checkpoint vào default pipeline.\n'),
        cell('code', setup),
        cell('markdown', '## Code nhúng\nKhông clone branch cũ hoặc cần push GitHub; bao gồm frozen reservation.'),
        cell('code', bootstrap),
        cell('markdown', '## Chạy hai GPU với công việc khác nhau\n'
             'Tải/kiểm dữ liệu → khóa partition/source/checksum → GPU0 cache train, GPU1 cache val '
             '→ unload hai backbone → GPU0 train residual, GPU1 train regularized. '
             'Dùng chung feature cache/seed/order/steps, train FP32 từ feature BGE FP16. '
             'Loss chỉ dùng CIRR train; val chỉ để đánh giá identity và kết quả cuối. '
             'Báo native metrics, mAP/Recall@1/5/10/25/50, NegRecall, native drift, loss/epoch, '
             'delta/CI theo nhóm ảnh. CIRR val đã được xem, không coi đây là test mới độc lập.\n\n'
             'Log trực tiếp: phase, gallery/text query đã xử lý/tổng, optimizer steps, epoch/seed, '
             'loss/drift/gradient norm, throughput/ETA và VRAM. Heartbeat15s đi kèm log thực. '
             'Batch OOM/nonfinite phải dừng, không tự đổi phương pháp; giữ ZIP từng phần, chưa resume. '
             'Không cố dùng hết VRAM: chỉ train head trên featurecache. Chưa chạy T4 thật.\n'),
        cell('code', run),
        cell('markdown', '## Tải kết quả\nZIP chứa featurecache,6checkpoint head thí nghiệm, config/protocol, '
             'source snapshot, metric/per-query/prediction, history và log; không chứa ảnh hoặc weights BGE. '
             'Latency cache evaluation là amortized batch time, không phải latency online end-to-end. '
             'Tải ZIP kể cả job lỗi. `valid_for_submission:false`.\n'),
        cell('code', "archive = archive_results()\nfrom IPython.display import FileLink, display\ndisplay(FileLink(str(archive)))\n"),
    ]
    for i, item in enumerate(cells):
        item['id'] = f'native-residual-{i}'
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                        'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}


if __name__ == '__main__':
    path = ROOT / 'outputs/legacy_notebooks/cirr_native_residual_dag.ipynb'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding='utf-8')
    print(path)
