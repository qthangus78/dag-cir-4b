"""Build the isolated vLLM/Hugging Face backend comparison pilot."""
from __future__ import annotations

import json
from pathlib import Path
from build_teacher_notebooks import cell

ROOT = Path(__file__).resolve().parents[1]


def notebook() -> dict:
    setup = '''\
from pathlib import Path
from datetime import datetime, timezone
import sys, json
INPUTS=Path('/kaggle/input')
WORK=Path('/kaggle/working')
RUN_ID='vllm_reranker_pilot_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
OUTPUT=WORK/RUN_ID
LOGS=WORK/(RUN_ID+'_logs')
CONFIG_NAME='configs/bge_qwen_vllm_pilot.yaml'
'''
    bootstrap = (ROOT / 'kaggle/offline_assets.py').read_text(encoding='utf-8') + '''
CODE=locate_component(INPUTS,WORK,'cirr-code')
verify_component(CODE,'cirr-code')
DATA=locate_component(INPUTS,WORK,'cirr-dataset')
read_manifest(DATA,'cirr-dataset')
CIRR=DATA/'CIRR'
RUNTIME=locate_component(INPUTS,WORK,'cirr-runtime')
verify_component(RUNTIME,'cirr-runtime')
if not (CODE/CONFIG_NAME).is_file():
    raise RuntimeError('Update cirr-code with the vLLM pilot bundle.')
sys.path.insert(0,str(CODE/'kaggle'))
from process_monitor import run_monitored
from teacher_notebook_runtime import results_zip
from vllm_notebook_runtime import install_vllm_environment
PYTHON,env=install_vllm_environment(CODE,WORK,LOGS)
print('Pilot: 32 queries, full gallery, 1600 pairs/backend. BGE remains Hugging Face.',flush=True)
'''
    run = '''\
try:
    run_monitored([str(PYTHON),'-B','-u',str(CODE/'pipeline_lab/run.py'),
        '--config',str(CODE/CONFIG_NAME),'--data-dir',str(CIRR),'--runtime-dir',str(RUNTIME),
        '--output-dir',str(OUTPUT),'--pipelines','bge','--retrieve-only'],env,LOGS/'retrieve')
    # Separate processes release GPU memory. Identical candidate cache for both engines.
    run_monitored([str(PYTHON),'-B','-u',str(CODE/'pipeline_lab/run.py'),
        '--worker','rerank','--name','bge','--output-dir',str(OUTPUT)],env,LOGS/'hf_reference')
    run_monitored([str(PYTHON),'-B','-u',str(CODE/'scripts/benchmark_vllm_reranker.py'),
        '--work-dir',str(OUTPUT)],env,LOGS/'vllm')
    comparison=json.loads((OUTPUT/'backend_comparison.json').read_text())
    print(json.dumps(comparison,indent=2))
finally:
    archive=results_zip(OUTPUT,LOGS)
    print('Download results or failure logs:',archive,flush=True)
'''
    download = '''\
archive=results_zip(OUTPUT,LOGS)
from IPython.display import FileLink,display
display(FileLink(str(archive)))
'''
    cells = [cell('markdown', '# Qwen Reranker: Hugging Face và vLLM local — pilot RTX6000\n\n'
        'TẠM CHƯA CHẠY trên RTX PRO6000: tài khoản bắt buộc Internet OFF, bootstrap hiện cần Internet. '
        'Cần wheelhouse offline trước khi sử dụng. T4 x2 có thể Internet ON để chuẩn bị dependencies. '
        'Gắn **3 Dataset**: cirr-code bản vLLM mới, cirr-dataset, cirr-runtime. '
        'Không cần teacher32B/student-backbone/teacher-deps. Không đổi notebook kernel/overlay cũ.\n\n'
        'BGE giữ Hugging Face.32query seed419, toàn2297ảnh, cùngTop50 và fusion; '
        'chạy HF trước rồi vLLM, không nạp hai bản model đồng thời. '
        'vLLM chạy in-process, không API AI độc quyền/cloudfallback.\n\n'
        'Đây là backend mới CHƯA được kiểm GPU Kaggle. Nếu dependency/CUDA/model/score API lỗi thì dừng và tải log; '
        'không tự chuyển về HF rồi báo vLLM thành công. Không tự chạy fullval hoặc promote. '
        'Chưa hứa tăng tốc, score/ranking có thể khác preprocessing/kernel.\n'),
        cell('code',setup),cell('markdown','## Input, venv và preflight\nCó heartbeat trong cài package/nạp engine.\n'),
        cell('code',bootstrap),cell('markdown','## So hai backend trên cùng input\n'
        'vLLM tự schedule theo token budget/max sequences, GPU memory utilization0,88. '
        'Log batch/query/pair/ảnh/ETA trực tiếp. Bộ nhớ vLLM lấy từ worker; peak có gồm engineinit/warmup.\n'),
        cell('code',run),cell('markdown','## Tải ZIP\nGửi kết quả để kiểm score parity, metric, thông lượng và VRAM; không nộp Codabench.\n'),
        cell('code',download)]
    for i,c in enumerate(cells): c['id']=f'vllm-pilot-{i}'
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}


if __name__=='__main__':
    p=ROOT/'outputs/legacy_notebooks/cirr_qwen_vllm_pilot_rtx6000.ipynb'
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(notebook(),ensure_ascii=False,indent=1),encoding='utf-8')
    print(p)
