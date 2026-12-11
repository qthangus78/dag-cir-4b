"""Build the offline BGE + Qwen reranker full CIRR-val notebook."""
from __future__ import annotations

import json
from pathlib import Path

from build_teacher_notebooks import cell

ROOT = Path(__file__).resolve().parents[1]


def notebook() -> dict:
    settings = '''\
from pathlib import Path
from datetime import datetime, timezone
import json, sys
INPUTS = Path('/kaggle/input')
WORK = Path('/kaggle/working')
RUN_ID = 'bge_qwen_full_val_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
OUTPUT = WORK / RUN_ID
LOGS = WORK / (RUN_ID + '_logs')
CONFIG_NAME = 'configs/bge_qwen_full_val_lab.yaml'
PROFILE = 'rtx6000_retrieval_bf16'
print('Run:', RUN_ID, 'Expected: 4181 queries / 2297 images / Top-50', flush=True)
'''
    bootstrap = (ROOT / 'kaggle/offline_assets.py').read_text(encoding='utf-8') + '''
CODE = locate_component(INPUTS, WORK, 'cirr-code')
verify_component(CODE, 'cirr-code')
if not (CODE / 'pipeline_lab/run.py').is_file() or not (CODE / CONFIG_NAME).is_file():
    raise RuntimeError('Update cirr-code with the full-val evaluation bundle.')
DATA = locate_component(INPUTS, WORK, 'cirr-dataset')
read_manifest(DATA, 'cirr-dataset')
CIRR = DATA / 'CIRR'
if not (CIRR / 'captions/cap.rc2.val.json').is_file():
    raise FileNotFoundError('CIRR val annotations are required.')
RUNTIME = locate_component(INPUTS, WORK, 'cirr-runtime')
runtime_manifest = verify_component(RUNTIME, 'cirr-runtime')
sys.path.insert(0, str(CODE / 'kaggle'))
from teacher_notebook_runtime import preflight, results_zip
from retrieval_notebook_runtime import install_retrieval_overlay
from process_monitor import run_monitored
env = install_retrieval_overlay(CODE, INPUTS, WORK, LOGS, RUNTIME)
preflight(CODE, PROFILE, env, LOGS, CONFIG_NAME)
print('Code:', CODE, '\\nCIRR:', CIRR, '\\nRuntime:', RUNTIME, flush=True)
'''
    run = '''\
# Same composition and fusion as the local lab; no head, gate or clone penalty.
# Runtime weights are checksum-verified in each child before loading.
command = [sys.executable, '-B', '-u', str(CODE / 'pipeline_lab/run.py'),
           '--config', str(CODE / CONFIG_NAME), '--data-dir', str(CIRR),
           '--runtime-dir', str(RUNTIME), '--output-dir', str(OUTPUT),
           '--queries', '0', '--pipelines', 'bge']
try:
    run_monitored(command, env, LOGS / 'evaluation')
finally:
    # Preserve logs and any completed rows even when evaluation fails.
    archive = results_zip(OUTPUT, LOGS)
    print('Results/log archive:', archive, flush=True)
comparison = json.loads((OUTPUT / 'comparison.json').read_text(encoding='utf-8'))
if not comparison['complete']:
    raise RuntimeError('Full validation is incomplete. Download logs; do not treat partial results as full val.')
selection = json.loads((OUTPUT / 'selection.json').read_text(encoding='utf-8'))
assert len(selection['query_ids']) == 4181 and selection['corpus_count'] == 2297
result = json.loads((OUTPUT / 'bge.result.json').read_text(encoding='utf-8'))
assert result['model_mode']['fallback_mode'] is False
assert result['audit']['total_parameters'] <= 4_000_000_000
print('Stage 1:', result['stage1_metrics'])
print('Final:', result['metrics'])
print('Parameter audit:', result['audit'])
print('Rerank profiling:', result['rerank_profiling'])
'''
    download = '''\
# This cell can also be run manually after a failed evaluation to recover logs.
archive = results_zip(OUTPUT, LOGS)
from IPython.display import FileLink, display
display(FileLink(str(archive)))
'''
    cells = [
        cell('markdown', '# BGE + Qwen Reranker — toàn bộ CIRR val\n\n'
             'RTX PRO 6000 96GB, Internet **OFF**. Gắn **4 Dataset**: `cirr-code` bản full-val mới, '
             '`cirr-dataset`, `teacher-deps`, và **cirr-runtime cũ** (có BGE + Qwen Reranker 2B). '
             '**Không cần teacher32B hoặc student-backbone**. Dùng teacher-deps đã khóa và '
             'bổ sung qwen-vl-utils/av/requests từ wheels có sẵn trong runtime.\n\n'
             '4181 query, toàn2297ảnh, loại reference, lấy Top50 và rerank đủ50. '
             'BGE native, không DAG head/gate/clone penalty. Fusion0,32 minmax(stage1)+0,68Pyes. '
             'BF16, image batch256; tự thử mixed-query batch16/32/64/128/256/512 theo throughput/VRAM. '
             'Mục tiêu allocated≤86GiB và còn≥6GiB; OOM chỉ chia batch, không đổi phương pháp. '
             'Khác batch1 local nên không hứa bit-identical. '
             'Không train/tune/PinPoint, không tạo submission.\n'),
        cell('code', settings),
        cell('markdown', '## Nhận diện Input, kiểm checksum và môi trường\n'
             'Tái dùng weights và wheelhouse cũ; giữ CUDA torch Kaggle. Kiểm checksum có thể mất vài phút.\n'),
        cell('code', bootstrap),
        cell('markdown', '## Chạy toàn bộ validation\n'
             'V2 đã chạy đủ trên RTX6000; pha rerank khoảng2giờ6phút. Run mới có thể khác. '
             'Log trực tiếp: galleryimages/tổng, query/pair/tổng, batch thử/chọn, ETA, throughput và VRAM. '
             'Ảnh lặp qua các query được gọi image_occurrences; số ảnh gallery là số ảnh duy nhất. '
             'Theo dõi heartbeat và log, '
             'không giới hạn query hoặc đổi cấu hình giữa run. Models chạy ở process riêng. '
             'Nếu lỗi/timeout, tải ZIP logs bằng cell cuối; journal chưa phải kết quả full và chưa hỗ trợ resume.\n'),
        cell('code', run),
        cell('markdown', '## Tải ZIP kết quả\n'
             'Gồm config, source hashes, provenance, stage1, predictions, raw rerank scores, '
             'metric và profiling. Không gồm ảnh/weights. Gửi ZIP để review; không nộp Codabench.\n'),
        cell('code', download),
    ]
    for index, item in enumerate(cells):
        item['id'] = f'full-val-{index}'
    return {'cells': cells, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}


if __name__ == '__main__':
    target = ROOT / 'outputs/legacy_notebooks/cirr_bge_qwen_full_val_rtx6000.ipynb'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding='utf-8')
    print(target)
