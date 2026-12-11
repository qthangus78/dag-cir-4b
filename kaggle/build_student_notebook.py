"""Build the offline RTX6000 teacher/student ablation notebook."""
from __future__ import annotations

import json
from pathlib import Path
import textwrap

from build_teacher_notebooks import cell

ROOT=Path(__file__).resolve().parents[1]


def notebook() -> dict:
    settings='''\
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, hashlib
INPUTS=Path('/kaggle/input')
WORK=Path('/kaggle/working')
RUN_ID='student_ablation_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
OUTPUT=WORK/RUN_ID
LOGS=WORK/(RUN_ID+'_logs')
CONFIG_NAME='configs/student_teacher_ablation.yaml'
PROFILE='rtx6000_32b_bf16'
MODEL_PATH=None
'''
    bootstrap=(ROOT/'kaggle/offline_assets.py').read_text(encoding='utf-8')+'''
CODE=locate_component(INPUTS,WORK,'cirr-code')
verify_component(CODE,'cirr-code')
if not (CODE/'scripts/run_student_ablation.py').is_file():
    raise RuntimeError('Update cirr-code with the student ablation archive.')
DATA=locate_component(INPUTS,WORK,'cirr-dataset')
read_manifest(DATA,'cirr-dataset')
CIRR=DATA/'CIRR'
for split in ['train','val']:
    if not (CIRR/f'captions/cap.rc2.{split}.json').is_file():
        raise FileNotFoundError('Full CIRR train and val are required.')
BGE_COMPONENT=locate_component(INPUTS,WORK,'student-backbone')
verify_component(BGE_COMPONENT,'student-backbone')
BGE=BGE_COMPONENT/'model'
sys.path.insert(0,str(CODE/'kaggle'))
from teacher_notebook_runtime import install_overlay, preflight, find_model, results_zip
from process_monitor import run_monitored
env=install_overlay(CODE,INPUTS,WORK,True,LOGS)
preflight(CODE,PROFILE,env,LOGS,'configs/student_teacher_labeling.yaml')
TEACHER=find_model(INPUTS,'Qwen/Qwen3-VL-32B-Instruct',MODEL_PATH)
print('CIRR:',CIRR,'BGE:',BGE,'teacher:',TEACHER,flush=True)
def run_phase(arguments, label):
    run_monitored([sys.executable,'-B','-u',*map(str,arguments)],env,LOGS/label)
'''
    prepare='''\
run_phase([CODE/'scripts/run_student_ablation.py','--phase','prepare',
           '--config',CODE/CONFIG_NAME,'--data-dir',CIRR,'--backbone-path',BGE,
           '--output-dir',OUTPUT],'prepare')
protocol=json.loads((OUTPUT/'protocol.json').read_text(encoding='utf-8'))
print({k:protocol[k] for k in ['allowed_train_images','allowed_train_queries','reserved_images','reserved_queries']})
'''
    teacher='''\
manifest=OUTPUT/'candidate_manifest.json'
teacher_output=OUTPUT/'teacher_training_labels'
reservation=CODE/'configs/audits/cirr_train_group_audit_v1.json'
run_phase([CODE/'scripts/benchmark_cirr_teacher.py','--config',CODE/'configs/student_teacher_labeling.yaml',
           '--profile',PROFILE,'--data-dir',CIRR,'--model-path',TEACHER,'--output-dir',teacher_output,
           '--candidate-manifest',manifest,'--candidate-manifest-sha256',hashlib.sha256(manifest.read_bytes()).hexdigest(),
           '--reservation',reservation,'--reservation-sha256',protocol['config']['audit_manifest_sha256']],
          'teacher_labels')
print((teacher_output/'quality_report.json').read_text(encoding='utf-8'))
'''
    train='''\
run_phase([CODE/'scripts/run_student_ablation.py','--phase','train','--config',CODE/CONFIG_NAME,
           '--data-dir',CIRR,'--output-dir',OUTPUT,'--teacher-output',teacher_output],'student_train')
comparison=json.loads((OUTPUT/'comparison.json').read_text(encoding='utf-8'))
if 'per_seed_deltas' in comparison:
    print('Overall score per-seed deltas:',comparison['per_seed_deltas'])
    print('Group bootstrap 95%:',comparison['group_bootstrap_95pct'])
    print('Conclusion:',comparison['interpretation'])
else:
    print(comparison['status'])
'''
    save='''\
# Exclude reusable feature arrays from the download. Keep trained heads, raw labels and protocol hashes.
import zipfile
archive=WORK/(RUN_ID+'_results.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for root in [OUTPUT,LOGS]:
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.name not in ['train_features.npz','val_features.npz']:
                z.write(path,root.name+'/'+path.relative_to(root).as_posix())
print('Download:',archive)
from IPython.display import FileLink,display
display(FileLink(str(archive)))
'''
    cells=[cell('markdown','# CIRR — teacher có giúp student? RTX6000 offline\n\n'
                'Gắn 5 Dataset: **cirr-code bản mới**, **cirr-dataset**, **teacher-deps**, **weights Qwen32B** và **student-backbone BGE**. '
                'Internet OFF, RTX PRO6000 96GB. Không cần kết quả audit ZIP hoặc cirr-runtime cũ.\n\n'
                'Loại toàn bộ nhóm audit đã reserve khỏi train/gallery mining. Tự mine1024 query ×3 ảnh chưa gán nhãn, '
                'teacher v2 chỉ xác nhận positive; không đổi nhãn gốc, không lấy negative/unknown làm nhãn mới. '
                'Không đưa ảnh/query/nhãn CIRR val hoặc PinPoint vào model teacher; hash val chỉ dùng để chống trùng split.\n\n'
                'Student = BGE frozen + DAG head, stage1 đơn ảnh. So backbone-only và hai nhánh original/teacher, '
                'cùng init,3 seed,8 epoch cố định, cùng batches/steps. Không chọn epoch tốt nhất từ val. '
                'Kết luận dựa trên CIRR val, chưa phải bằng chứng test ẩn hoặc pipeline reranker cuối.\n'),
           cell('code',settings),cell('markdown','## Mount, dependencies và GPU\nKhông thay torch Kaggle; tái dùng wheelhouse cũ.\n'),
           cell('code',bootstrap),cell('markdown','## Tách dữ liệu, cache BGE và mine candidates\n'
                'Kiểm hash ảnh và loại nhóm train trùng byte với val; có thể mất vài phút. Cache dùng chung cho hai nhánh.\n'),
           cell('code',prepare),cell('markdown','## Teacher gán nhãn train mới\n'
                'Tự thử batch4/8/16/32/48 theo VRAM trên train, chia nhỏ khi OOM; không đổi pixel/prompt. '
                'Chưa đo thời gian full; có thể mất hơn một giờ tùy phần cứng và độ dài output.\n'),
           cell('code',teacher),cell('markdown','## Train hai nhánh và đánh giá full CIRR val\n'
                'Original targets weight1; teacher positives weight0.25, chuẩn hóa theo query. '
                'Nếu không có positive mới, dừng so sánh và báo rõ; không giả vờ có lợi ích.\n'),
           cell('code',train),cell('markdown','## Tải kết quả\n'
                'ZIP gồm comparison, metric từng seed/query, checkpoints, nhãn teacher thô, manifest và log. '
                'Không chứa weights BGE/teacher hoặc ảnh. Gửi ZIP để kiểm tra; không nộp ZIP này lên Codabench.\n'),cell('code',save)]
    for i,c in enumerate(cells): c['id']=f'student-cell-{i}'
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                                   'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}


if __name__=='__main__':
    target=ROOT/'outputs/legacy_notebooks/cirr_student_teacher_ablation_rtx6000.ipynb'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(notebook(),ensure_ascii=False,indent=1),encoding='utf-8')
    print(target)
