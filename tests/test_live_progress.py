"""Live log propagation through a worker parent, plus truthful counters."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

from pipeline_lab.progress import run_streamed, show_progress
from pipeline_lab.batching import calibrate


class TestLiveProgress(unittest.TestCase):
    def test_backbone_callback_keeps_embeddings_and_prefetch_loop(self) -> None:
        import importlib.util
        if importlib.util.find_spec('torch') is None:
            self.skipTest('torch is optional')
        import torch
        import numpy as np
        from concurrent.futures import ThreadPoolExecutor
        from src.models.backbones import BGEVLLargeBackbone
        encoder = object.__new__(BGEVLLargeBackbone)
        encoder.embed_dim = 2
        encoder._load_pixels = lambda paths: torch.tensor([[float(len(p)), 1.] for p in paths])
        encoder._raw_image_features = lambda pixels: pixels
        progress = []
        with ThreadPoolExecutor(max_workers=1) as executor:
            encoder._prefetch = executor
            before = encoder.encode_images_raw(['a','bb','ccc','dddd','eeeee'], batch_size=2)
            after = encoder.encode_images_raw(['a','bb','ccc','dddd','eeeee'], batch_size=2,
                progress_callback=lambda done, total: progress.append((done,total)))
        np.testing.assert_array_equal(before, after)
        self.assertEqual(progress, [(2,5),(4,5),(5,5)])

    def test_worker_console_and_file_receive_same_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / 'worker.log'
            console = io.StringIO()
            with redirect_stdout(console):
                code = run_streamed([sys.executable, '-u', '-c',
                    'print("[calibration] START batch=16", flush=True); '
                    'print("[rerank] pairs=50/100", flush=True)'], log, Path.cwd())
            self.assertEqual(code, 0)
            self.assertEqual(console.getvalue(), log.read_text())
            self.assertIn('[calibration] START batch=16', console.getvalue())

    def test_line_is_forwarded_before_next_line_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / 'worker.log'
            console = io.StringIO()
            class Stream:
                def __iter__(self):
                    yield 'first\n'
                    # The first line must already be visible and durable here.
                    self_outer.assertEqual(console.getvalue(), 'first\n')
                    self_outer.assertEqual(log.read_text(), 'first\n')
                    yield 'last\n'
                def close(self):
                    pass
            self_outer = self
            process = Mock(stdout=Stream())
            process.wait.return_value = 0
            with patch('pipeline_lab.progress.subprocess.Popen', return_value=process), redirect_stdout(console):
                self.assertEqual(run_streamed(['worker'], log, Path.cwd()), 0)

    def test_eta_memory_and_image_occurrence_labels(self) -> None:
        console = io.StringIO()
        with patch('pipeline_lab.progress.time.perf_counter', return_value=15), \
             patch('pipeline_lab.progress.cuda_memory', return_value={'allocated_gib': 12}), redirect_stdout(console):
            row = show_progress('rerank', 50, 100, 5, 'pairs', queries='1/2', image_occurrences='100/200')
        self.assertEqual(row['eta_seconds'], 10)
        self.assertEqual(row['per_second'], 5)
        self.assertEqual(row['allocated_gib'], 12)
        self.assertIn('image_occurrences=100/200', console.getvalue())

    def test_calibration_announces_attempts_and_selected_batch(self) -> None:
        gpu = Mock()
        gpu.is_available.return_value = True
        gpu.mem_get_info.return_value = (80 * 2**30, 96 * 2**30)
        gpu.max_memory_allocated.return_value = 8 * 2**30
        gpu.max_memory_reserved.return_value = 9 * 2**30
        fake_torch = Mock(cuda=gpu)
        fake_torch.cuda.OutOfMemoryError = type('FakeOOM', (RuntimeError,), {})
        console = io.StringIO()
        with patch.dict(sys.modules, {'torch': fake_torch}), \
             patch('pipeline_lab.batching.cleanup_cuda'), redirect_stdout(console):
            result = calibrate([1, 2, 3, 4], {'candidates': [2, 4], 'target_allocated_gib': 86, 'min_free_gib': 6},
                               lambda values: values, lambda report: None)
        self.assertIn('START batch=2', console.getvalue())
        self.assertIn('START batch=4', console.getvalue())
        self.assertIn(f'SELECTED batch={result["selected_batch"]}', console.getvalue())
