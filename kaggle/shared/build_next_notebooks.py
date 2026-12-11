"""Generate the next two controlled runs; retain previous notebook bytes locally."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from build_ensemble_notebooks import cell, notebook as old_ensemble, source_archive

ROOT = Path(__file__).resolve().parents[2]
RTX_PATH = ROOT / 'kaggle/rtx6000_offline/cirr_bge_clipstral_qwen_hf.ipynb'
T4_PATH = ROOT / 'kaggle/t4x2_online/cirr_native_residual_dag.ipynb'


def t4_payload() -> bytes:
    return source_archive([ROOT / name for name in (
        'scripts/run_native_residual_ablation.py', 'scripts/benchmark_residual_qwen.py',
        'kaggle/shared/native_residual_runtime.py', 'kaggle/shared/residual_qwen_runtime.py',
        'configs/audits/cirr_train_group_audit_v1.json')])


def common_setup(prefix: str, limit: int) -> str:
    return '''from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, sys, zipfile
RUN_ID = PREFIX + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
RUN_WORK = Path('/tmp/cirr_next') / RUN_ID
LOGS = Path('/kaggle/working') / RUN_ID / 'logs'
RUN_WORK.mkdir(parents=True, exist_ok=False)
LOGS.mkdir(parents=True, exist_ok=False)
os.environ.update(PYTHONUNBUFFERED='1', HF_HUB_DISABLE_TELEMETRY='1',
                  HF_HOME='/tmp/cirr_next/hf_cache')
QUERY_LIMIT = LIMIT  # T4: 128 pilot, 0 full val. RTX: keep 0.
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
        if config.is_file():
            stream.write(config, 'experiment.yaml')
    temporary.replace(archive)
    return archive
'''.replace('PREFIX', repr(prefix)).replace('= LIMIT ', f'= {limit} ')


def document(title: str, setup: str, bootstrap: str, run: str, method: str, outputs: str) -> dict[str, Any]:
    cells = [cell('markdown', title), cell('code', setup),
             cell('markdown', '## Chuẩn bị code\nKiểm checksum; lỗi vẫn giữ ZIP log. Không cần commit/push.'),
             cell('code', bootstrap), cell('markdown', '## Chạy có log trực tiếp\n' + method),
             cell('code', run), cell('markdown', '## Tải kết quả\n' + outputs),
             cell('code', "archive = archive_results()\nfrom IPython.display import FileLink, display\ndisplay(FileLink(str(archive)))\n")]
    for i, item in enumerate(cells):
        item['id'] = f'next-run-{i}'
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                        'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}


def execution(runtime: str, extra: str) -> str:
    return f'''sys.path.insert(0, str(CODE / 'kaggle'))
from process_monitor import run_monitored
try:
    run_monitored([sys.executable, '-B', '-u', str(CODE / {runtime!r}),
                   '--work', str(RUN_WORK), '--logs', str(LOGS),
                   '--query-limit', str(QUERY_LIMIT){extra}],
                  dict(os.environ, PYTHONIOENCODING='utf-8'), LOGS / 'bootstrap')
finally:
    print('Complete/partial ZIP:', archive_results(), flush=True)
report = json.loads((RUN_WORK / 'results/comparison.json').read_text(encoding='utf-8'))
if not report.get('complete'):
    raise RuntimeError('Incomplete experiment; download logs and keep original results')
print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
'''


def rtx_notebook() -> dict[str, Any]:
    bootstrap = ''.join(old_ensemble(False)['cells'][3]['source'])
    bootstrap += '''
if not (CODE / 'configs/kaggle/bge_depth_rtx6000.yaml').is_file():
    raise RuntimeError('Attach new bge_depth_v4 code Dataset; keep the three existing data/deps/runtime Inputs')
'''
    return document('# RTX PRO6000 OFF Internet — BGE50 so BGE100 + Qwen HF\n\n'
        '**Full4181query/toàn2297ảnh CIRR val.** Chỉ BGE/Qwen, không Clipstral/head/train. '
        'Gắn4Input: code mới bge_depth_v4, cirr-dataset, teacher-deps, cirr-runtime cũ. '
        'Không cần cirr-ensemble-extra. Internet bắt buộc OFF; BF16.\n\n'
        'α0,68 khóa trước run; thêm α0 làm đối chứng stage1. Không sweep alpha. '
        'Mỗi cặp trong BGE100 chấm một lần, BGE50 dùng lại đúng score của subset. '
        'Hai pool cùng output50. Tổng2.555.148.545param gồm indexing. '
        'Pilot cũ chỉ gợi ý tăng nhẹ; fullval này chưa được chạy.\n',
        common_setup('bge_depth_rtx6000_', 0) + "EXPERIMENT = 'bge-depth'\n",
        bootstrap, execution('kaggle/shared/ensemble_runtime.py', ", '--mode', 'offline', '--experiment', EXPERIMENT"),
        'Kiểm4Input/checksum/dependency/CUDA → BGE Top100 fullval → unload BGE → Qwen HF '
        'warmup/calibrate16..512 → chấm418.100cặp duy nhất → replay BGE50/BGE100, α0/0,68 trên CPU. '
        'Dự kiến số cặp riêng hai arm627.150, tránh209.050cặp lặp. '
        'Log từng phase, gallery/query/pair counters, batch thử/chọn, tốc độ/ETA, VRAM allocated/reserved/free. '
        'Báo delta/CI bằng2000groupbootstrap, không tự promote. '
        'OOM chỉ chia batch; batch1 lỗi phải dừng. Indexing/calibration tách inference; '
        'completion span không phải latency online serial. Không resume.',
        'ZIP chứa selection/source/config/hashes, retrieval, shared scores,4replay, metric/profiling và log; '
        'không ảnh/weights. Có thể chạy cell tải lại sau lỗi. Giữ nguyên ZIP; valid_for_submission:false, không nộp.')


def t4_notebook() -> dict[str, Any]:
    content = t4_payload()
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
    print('Current code verified:', SOURCE_SHA256, flush=True)
except BaseException:
    import traceback
    (LOGS / 'bootstrap_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    print('Bootstrap logs:', archive_results(), flush=True)
    raise
'''
    return document('# LỊCH SỬ — T4x2 native/residual DAG + Qwen HF\n\n'
        '**Không dùng cho mục tiêu public pretrained hiện tại.** Dùng ba notebook từ '
        '`kaggle/shared/build_public_notebooks.py`; xem docs/kaggle-public-pretrained.md.\n\n'
        '**Pipeline khác RTX: kiểm hiệu quả head sau rerank.** Gắn Input **cirr-dataset bạn đã upload** '
        '(cùng Dataset RTX, không cần upload lại). Source nhúng có SHA256, không cần code Dataset. '
        'CIRR đọc từ Input; chỉ tải dependencies và đúng revision BGE/Qwen qua Internet. '
        'Không tải CIRR từ mirror, Clipstral hoặc teacher. Thiếu/sai Input thì dừng, không tự đổi nguồn. '
        'Chọn T4x2, Internet ON. FP16 BGE/Qwen; cache và head FP32.\n\n'
        '**Mặc định pilot128query/toàn2297ảnh** vì tích hợp mới chưa chạy GPU. '
        'Sau review pilot, đặt QUERY_LIMIT=0 cho full4181query trong run mới. '
        'Tự tái tạo cache và train λ1 từ CIRR train đã guard/reserve,3seed42/43/44,8epoch cuối; '
        'không chọn best seed và không cần upload checkpoint cũ. '
        'Không chạy lại nhánh λ0. Stage1 training giữ nguyên protocol đã đo; '
        'native là đối chứng trong cùng run, cùng caption normalization, pool50 và α0,68. '
        'Tổng2.555.148.545param native+Qwen,2.566.168.321param mỗi head+Qwen.\n',
        common_setup('residual_qwen_t4x2_', 128), bootstrap,
        execution('kaggle/shared/residual_qwen_runtime.py', ''),
        'GPU0 cache train/GPU1 cache val → unload BGE → GPU0 train3head regularized '
        '→ truy hồi native/3seed Top50 từ cùng cache → unload head → '
        '**hai GPU chia query** và score union candidate của4arm, mỗi cặp chỉ một lần '
        '(trừ warmup/probe). Cả hai GPU cùng Qwen HF; mỗi GPU calibrate4/8/16/32 trong12GiB/free≥2GiB. '
        'Giữ log phase, identity check, epoch/loss/drift, query/pair/tổng, throughput/ETA/VRAM. '
        'Nếu một worker lỗi thì toàn comparison chưa complete; không đổi model/dtype/prompt để tiếp tục. '
        'OOM rerank chỉ chia batch; training OOM/nonfinite phải dừng. Chưa resume. '
        'Bootstrap theo nhóm báo delta native/regularized ở α0 và0,68; không sweep/select seed. '
        'CIRR val đã xem, CI không chứng minh private-test gain. Đây là native và3head riêng, không ensemble3head.',
        'ZIP giữ cache,3checkpoint, protocol/source/config/checksums, rawscore/journals,8replay và per-query/CI. '
        'Latency head trên cache và thời gian rerank hai GPU không phải online end-to-end serial latency. '
        'Giữ ZIP cả khi lỗi. valid_for_submission:false; không promote checkpoint hoặc nộp.')


def main() -> None:
    for path, value in ((RTX_PATH, rtx_notebook()), (T4_PATH, t4_notebook())):
        rendered = json.dumps(value, ensure_ascii=False, indent=1).encode('utf-8')
        if path.exists():
            previous = path.read_bytes()
            if previous == rendered:
                print(f'Unchanged: {path}')
                continue
            backup = ROOT / 'outputs/notebook_versions' / (path.stem + '_' + hashlib.sha256(previous).hexdigest()[:16] + '.ipynb')
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists() and backup.read_bytes() != previous:
                raise ValueError('Notebook backup collision')
            if not backup.exists():
                backup.write_bytes(previous)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(rendered)
        print(path)


if __name__ == '__main__':
    main()
