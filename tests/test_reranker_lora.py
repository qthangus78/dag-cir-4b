"""Tests for shared decoder LoRA helpers."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
from lora_data import check_row, save, sha
from lora_v10_plan import settings
from src.data.schemas import CIRQuery

try:
    import torch
except ImportError:
    torch = None


class DataValidationTests(unittest.TestCase):
    def test_reject_overlap_unknown_and_reference(self) -> None:
        query = CIRQuery("q", ["a"], ["file_a"], "blue")
        for negative in ("a", "b", "c", "d"):
            row = dict(source="CIRR", positive_ids=["b"], hard_negative_ids=[negative])
            with self.assertRaises(ValueError):
                check_row(row, query, "CIRR", dict(a="file_a", b="file_b", c="file_a"),
                          {"b"}, {"a", "b", "c", "d"})


@unittest.skipIf(torch is None, "Optional PyTorch dependency")
class TrainingTests(unittest.TestCase):
    def test_frozen_adapter_retries_the_same_group_on_oom(self) -> None:
        from unittest.mock import Mock
        from pinpoint_frozen_adapter import FrozenAdapterVerifier

        verifier = FrozenAdapterVerifier.__new__(FrozenAdapterVerifier)
        verifier.limit, verifier.tokens, verifier.ooms = 100, 65536, 0
        verifier._forward = Mock(side_effect=[torch.cuda.OutOfMemoryError(), {"q": {}}])
        group = [Mock()]
        self.assertIn("q", verifier.score(group))
        self.assertEqual((verifier.limit, verifier.tokens, verifier.ooms), (50, 32768, 1))
        self.assertEqual([call.args[0] for call in verifier._forward.call_args_list], [group, group])

    def test_batch_limits_and_scheduler(self) -> None:
        from lora_train import schedule
        from lora_vision import batches
        lengths = [9, 1, 16, 8, 11, 20]
        result = list(batches(lengths, 32, 2))
        self.assertCountEqual(sum(result, []), range(len(lengths)))
        for batch in result:
            self.assertLessEqual(len(batch), 2)
            self.assertLessEqual(len(batch) * ((max(lengths[i] for i in batch)+7)//8*8), 32)
        self.assertGreater(schedule(0, 3, 12), 0)
        self.assertEqual(schedule(2, 3, 12), 1)
        self.assertEqual(schedule(12, 3, 12), 0)

    def test_cache_integrity(self) -> None:
        from lora_vision import Cache
        with TemporaryDirectory() as tmp:
            cfg = dict(settings(), cache_ram_gib=0)
            cache = Cache(Path(tmp), cfg, ["k"])
            value = torch.arange(24).to(torch.bfloat16).reshape(4, 2, 3)
            cache.put("k", [1, 2, 4], value)
            if "k" not in cache.index:
                self.skipTest("Not enough temporary space")
            self.assertTrue(torch.equal(value, cache.get("k")[1]))
            cache.index["k"][0].write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                cache.get("k")

    def test_cache_storage_failure(self) -> None:
        from lora_vision import Cache, GiB
        feature = torch.arange(24).to(torch.bfloat16).reshape(4, 2, 3)
        grid = [1, 2, 4]
        for failure in (errno.EROFS, errno.ENOSPC):
            with self.subTest(failure=failure), TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, CIR_VISION_RAM_ONLY="0"), \
                    patch("lora_vision.shutil.disk_usage", return_value=SimpleNamespace(free=200*GiB)):
                cache = Cache(Path(tmp), settings(), ["good", "bad", "next"])
                cache.put("good", grid, feature)
                with patch.object(Path, "open") as opener:
                    stream = opener.return_value.__enter__.return_value
                    stream.write.side_effect = OSError(failure, "disk unavailable")
                    cache.put("bad", grid, feature)
                    cache.put("next", grid, feature)
                    stream.write.assert_called_once()
                self.assertEqual(set(cache.index), {"good"})
                self.assertTrue(torch.equal(cache.get("bad")[1], feature))
                cache.ram.clear()
                self.assertIsNone(cache.get("bad"))
                self.assertTrue(torch.equal(cache.get("good")[1], feature))

    def test_ram_only_and_unexpected_errors(self) -> None:
        from lora_vision import Cache
        with TemporaryDirectory() as tmp, patch.dict(os.environ, CIR_VISION_RAM_ONLY="1"):
            root = Path(tmp)/"train"
            cache = Cache(root, settings(), ["k"])
            cache.put("k", [1, 2, 4], torch.ones(4, 2, 3, dtype=torch.bfloat16))
            self.assertIsNotNone(cache.get("k"))
            self.assertFalse(root.exists())
        with patch.dict(os.environ, CIR_VISION_RAM_ONLY="0"), patch.object(Path, "mkdir") as mkdir:
            mkdir.side_effect = OSError(errno.EROFS, "read only")
            self.assertFalse(Cache(Path("train"), settings(), ["k"]).allowed)
            mkdir.side_effect = OSError(errno.EIO, "unexpected")
            with self.assertRaises(OSError):
                Cache(Path("train"), settings(), ["k"])

    def test_changed_checkpoint_is_rejected(self) -> None:
        from lora_train import verify

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "weights.pt").write_bytes(b"weights")
            save(path / "state.json", dict(identity={"v": 10}, files={"weights.pt": sha(path / "weights.pt")}))
            verify(path, {"v": 10})
            with self.assertRaises(ValueError):
                verify(path, {"v": 9})
            (path / "weights.pt").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                verify(path, {"v": 10})

    def test_resume_restores_optimizer_schedule_and_random_state(self) -> None:
        import numpy as np
        from lora_train import Trainer

        class Tiny(torch.nn.Linear):
            def save_pretrained(self, path: Path, **kwargs: object) -> None:
                torch.save(self.state_dict(), path/"weights.pt")
        with TemporaryDirectory() as tmp, patch("torch.cuda.get_rng_state", return_value=torch.zeros(1)), \
                patch("torch.cuda.set_rng_state"), patch("lora_train.load_adapter") as load:
            root = Path(tmp)
            load.side_effect = lambda m, p, _: m.load_state_dict(torch.load(p/"weights.pt", weights_only=True))
            trainer = Trainer(dict(settings(), warmup=1), Tiny(1, 1), root, {}, 3)
            trainer.model(torch.ones(1, 1)).sum().backward()
            trainer.optimizer.step()
            trainer.scheduler.step()
            trainer.state.step = 1
            trainer.snapshot("epoch_1")
            before = sha(root/"epoch_1/weights.pt")
            trainer.snapshot("last")
            expected = random.random(), np.random.rand(), torch.rand(1).item()
            other = Trainer(dict(settings(), warmup=1), Tiny(1, 1), root, {}, 3)
            other.resume(root/"last")
            self.assertEqual((random.random(), np.random.rand(), torch.rand(1).item()), expected)
            self.assertEqual(other.scheduler.last_epoch, 1)
            self.assertTrue(other.optimizer.state)
            torch.testing.assert_close(other.model.weight, trainer.model.weight)
            for k in (2, 3):
                other.snapshot(f"epoch_{k}")
            self.assertEqual(before, sha(root/"epoch_1/weights.pt"))
