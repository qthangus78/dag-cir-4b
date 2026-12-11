"""Generate thin teacher benchmark notebooks for RTX offline and T4 online."""
from __future__ import annotations

import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def cell(kind: str, source: str) -> dict:
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook(offline: bool) -> dict:
    profile = "rtx6000_32b_bf16" if offline else "t4_8b_fp16"
    title = "RTX PRO 6000 96 GB — offline, Qwen3-VL-32B" if offline else "T4 x2 — Internet ON, Qwen3-VL-8B"
    inputs = ("Gắn **cirr-code bản mới**, **cirr-dataset hiện có**, **teacher-deps** và **qwen3vl32b**. "
              "Dataset model phải chứa file weights đã giải nén trong thư mục `model/`, không chỉ một ZIP 67 GB."
              if offline else "Gắn **cirr-code bản mới** và **cirr-dataset hiện có**. Bật Internet và chọn GPU T4 x2. "
              "Notebook tải thư viện và model 8B đã khóa revision; không cần cirr-runtime cũ.")
    settings = textwrap.dedent(f'''\
        from pathlib import Path
        from datetime import datetime, timezone
        import os, sys, json
        PROFILE = {profile!r}
        OFFLINE = {offline!r}
        CONFIG_NAME = 'configs/offline_teacher_benchmark.yaml'  # Reproduce v1; opt in to _v2.yaml for a development experiment.
        LIMIT_QUERIES = 32  # Development comparison only; do not auto-label full train from this pilot.
        MODEL_PATH = None  # RTX: auto-detect model Dataset; optionally set the full model directory.
        INPUTS = Path('/kaggle/input')
        WORK = Path('/kaggle/working')
        RUN_ID = PROFILE + '_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        OUTPUT = WORK / RUN_ID
        LOGS = WORK / (RUN_ID + '_logs')
        print('Run:', RUN_ID, 'query limit:', LIMIT_QUERIES, flush=True)
    ''')
    bootstrap = (ROOT / "kaggle/offline_assets.py").read_text(encoding="utf-8")
    bootstrap += textwrap.dedent('''

        CODE = locate_component(INPUTS, WORK, 'cirr-code')
        code_manifest = verify_component(CODE, 'cirr-code')
        if code_manifest.get('teacher_status') != 'benchmark_only' or not (CODE / 'kaggle/teacher_notebook_runtime.py').is_file():
            raise RuntimeError('Update cirr-code Dataset to the new teacher-notebook code ZIP.')
        DATA = locate_component(INPUTS, WORK, 'cirr-dataset')
        data_manifest = read_manifest(DATA, 'cirr-dataset')
        CIRR = DATA / 'CIRR'
        if not (CIRR / 'captions/cap.rc2.train.json').is_file():
            raise FileNotFoundError('CIRR train annotations not found in data Dataset')
        sys.path.insert(0, str(CODE / 'kaggle'))
        from teacher_notebook_runtime import install_overlay, preflight, find_model, prepare_online_model, run_benchmark, results_zip
        print('Code:', CODE, '\\nCIRR:', CIRR, flush=True)
        print('Data manifest loaded; selected input images are hashed by the benchmark. No full gallery hash scan.', flush=True)
    ''')
    environment = textwrap.dedent('''\
        env = install_overlay(CODE, INPUTS, WORK, OFFLINE, LOGS)
        report = preflight(CODE, PROFILE, env, LOGS, CONFIG_NAME)
        print('Preflight passed. The subprocess uses a pinned dependency overlay; Kaggle torch is preserved.', flush=True)
    ''')
    model = (textwrap.dedent('''\
        MODEL = find_model(INPUTS, 'Qwen/Qwen3-VL-32B-Instruct', MODEL_PATH)
        print('Read-only model mount:', MODEL, flush=True)
        ''') if offline else textwrap.dedent('''\
        MODEL = prepare_online_model(CODE, PROFILE, env, LOGS)
        print('Temporary model snapshot:', MODEL, flush=True)
        '''))
    run = textwrap.dedent('''\
        run_benchmark(CODE, CIRR, MODEL, PROFILE, LIMIT_QUERIES, OUTPUT, LOGS, env, CONFIG_NAME)
        quality = json.loads((OUTPUT / 'quality_report.json').read_text(encoding='utf-8'))
        print(json.dumps(quality, indent=2))
    ''')
    save = textwrap.dedent('''\
        archive = results_zip(OUTPUT, LOGS)
        print('Download:', archive, '\\nContains reports, judgments and logs; no model weights.', flush=True)
        from IPython.display import FileLink, display
        display(FileLink(str(archive)))
    ''')
    cells = [cell("markdown", f"# CIRR teacher benchmark — {title}\n\n{inputs}\n\n"
                  "Chỉ CIRR train; không dùng PinPoint. Đây là pilot đánh giá teacher, chưa sinh pseudo-label full hay train student. "
                  "V1 32B đã chạy trên Kaggle; prompt v2 đang thử nghiệm, chưa chứng minh cải thiện chất lượng. "
                  "Điểm đo là khớp protocol CIRR, không phải nhãn ngữ nghĩa được xác minh độc lập. "
                  "Bộ chạy dừng khi thiếu GPU/weights, không tự thay model.\n"),
             cell("code", settings), cell("markdown", "## Tìm source và CIRR\nChỉ dò mount root; ZIP code/data được giải nén một lần theo manifest.\n"),
             cell("code", bootstrap), cell("markdown", "## Thư viện và CUDA preflight\nCài thư viện vào overlay cho subprocess; không thay torch/torchvision của Kaggle.\n"),
             cell("code", environment), cell("markdown", "## Chuẩn bị model\nCó heartbeat khi tải hoặc kiểm checksum. Không chép weights 32B vào working.\n"),
             cell("code", model), cell("markdown", "## Chạy pilot\n32 query tạo 64 cặp có nhãn. Mỗi run dùng thư mục output mới.\n"),
             cell("code", run), cell("markdown", "## Lưu kết quả\nTải ZIP kết quả trước khi dừng session; gửi quality_report.json và console.log để đối chiếu.\n"),
             cell("code", save)]
    for index, item in enumerate(cells):
        item["id"] = f"teacher-cell-{index}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def audit_notebook() -> dict:
    value = notebook(True)
    value["cells"][0]["source"] = [
        "# CIRR — kiểm chứng độc lập theo nhóm ảnh, RTX6000 offline\n\n",
        "Dùng lại CIRR, teacher-deps và weights32B; chỉ cập nhật code. Manifest cố định512 nhóm/1024 cặp, loại development theo log đã lưu và ảnh trùng byte.\n\n",
        "Batch được hiệu chỉnh bằng ảnh development đã thấy, thử2/4/8/16, mục tiêu allocated≤86GiB và chừa6GiB. Không thay prompt/độ phân giải để lấp VRAM.\n\n",
        "Không đổi selection/prompt sau khi xem kết quả; đây là audit protocol CIRR, không phải nhãn semantic độc lập. Thiếu log cũ và near-duplicate semantic không được chứng nhận.\n"]
    source = "".join(value["cells"][1]["source"])
    source = source.replace("configs/offline_teacher_benchmark.yaml", "configs/teacher_group_audit.yaml")
    source = source.replace("# Reproduce v1; opt in to _v2.yaml for a development experiment.", "# Frozen v2/no-retry audit methodology.")
    source = source.replace("LIMIT_QUERIES = 32", "LIMIT_QUERIES = None")
    source = source.replace("RUN_ID = PROFILE + '_'", "RUN_ID = 'group_audit_' + PROFILE + '_'")
    source = source.replace("# Development comparison only; do not auto-label full train from this pilot.",
                            "# Frozen 512-group audit; cannot subset with --limit-queries.")
    value["cells"][1]["source"] = source.splitlines(keepends=True)
    value["cells"][8]["source"] = ["## Chạy audit512 nhóm\nĐầu tiên kiểm manifest và calibrate batch bằng development; sau đó mới chạy1024 cặp chưa dùng. Kích thước batch thực và mọi OOM đều được ghi log.\n"]
    return value


def main() -> None:
    destination = ROOT / 'outputs/legacy_notebooks'
    destination.mkdir(parents=True, exist_ok=True)
    for offline, name in ((True, "cirr_teacher_rtx6000_offline.ipynb"), (False, "cirr_teacher_t4x2_online.ipynb")):
        (destination / name).write_text(json.dumps(notebook(offline), ensure_ascii=False, indent=1), encoding="utf-8")
        print(destination / name)
    name = "cirr_teacher_group_audit_rtx6000.ipynb"
    (destination / name).write_text(json.dumps(audit_notebook(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(destination / name)


if __name__ == "__main__":
    main()
