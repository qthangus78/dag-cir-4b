from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
from process_monitor import run_monitored, stop_process_group
from src.data.cirr_dataset import CIRRDataset


class CountingCIRR(CIRRDataset):
    def _resolve_image_path(self, relative: str) -> str:
        self.resolutions = getattr(self, "resolutions", 0) + 1
        return str(self.root_dir / relative)


class TestCIRRDiagnostics(unittest.TestCase):
    def test_official_known_reference_never_repeats_path_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "captions").mkdir()
            (root / "image_splits").mkdir()
            (root / "image_splits/split.rc2.train.json").write_text(json.dumps({"r": "r.png", "t": "t.png"}))
            annotations = [{"pairid": i, "reference": "r", "target_hard": "t", "caption": "change",
                            "img_set": {"members": ["r", "t"]}} for i in range(100)]
            (root / "captions/cap.rc2.train.json").write_text(json.dumps(annotations))
            progress = []
            ds = CountingCIRR(root, split="train", progress_callback=lambda *event: progress.append(event))
            self.assertEqual(ds.resolutions, 2)
            self.assertEqual(ds.queries[0].reference_paths, [str(root / "r.png")])
            self.assertEqual(progress, [("corpus paths", 2, 2), ("query annotations", 100, 100)])

    def test_unified_known_reference_is_lazy_and_missing_reference_still_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "corpus.json").write_text(json.dumps([{"image_id": "r", "image_path": "r.png"}]))
            (root / "queries.json").write_text(json.dumps([
                {"query_id": "q", "reference_ids": ["r", "missing"], "modification_text": "change"}]))
            ds = CountingCIRR(root)
            self.assertEqual(ds.resolutions, 2)  # one corpus image, one genuinely missing ID
            self.assertEqual(ds.queries[0].reference_paths[-1], str(root / "missing"))

    def test_monitor_heartbeats_during_silent_child_and_captures_output(self) -> None:
        import os
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            run_monitored([sys.executable, "-u", "-c", "import time; time.sleep(.4); print('done')"],
                          dict(os.environ), output, interval=0.1)
            log = (output / "console.log").read_text()
            self.assertIn("[watch]", log)
            self.assertIn("done", log)
            self.assertTrue((output / "process_status.json").is_file())

    def test_stopping_owned_process_group_stops_descendants(self) -> None:
        import os
        import psutil
        program = "import subprocess,sys,time; child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); print(child.pid,flush=True); time.sleep(30)"
        process = subprocess.Popen([sys.executable, "-u", "-c", program], stdout=subprocess.PIPE,
                                   text=True, start_new_session=os.name == "posix")
        try:
            child_pid = int(process.stdout.readline().strip())
            stop_process_group(process)
            process.wait(timeout=5)
            if psutil.pid_exists(child_pid):
                self.assertEqual(psutil.Process(child_pid).status(), psutil.STATUS_ZOMBIE)
        finally:
            stop_process_group(process)
            process.stdout.close()

