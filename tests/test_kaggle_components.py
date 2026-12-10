from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "kaggle"))

from offline_assets import locate_component, safe_extract, verify_component
from package_kaggle_components import build_code, build_dataset, finish_component
from src.data.cirr_dataset import CIRRDataset
from src.data.schemas import DatasetSplitGuard


class TestKaggleComponents(unittest.TestCase):
    def test_full_cirr_package_has_all_splits_and_train_loader_stays_train(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            for split in ("train", "val", "test1"):
                image = root / split / f"{split}.png"
                image.parent.mkdir(parents=True)
                image.write_bytes(b"image")
                (root / "captions").mkdir(exist_ok=True)
                (root / "image_splits").mkdir(exist_ok=True)
                (root / "image_splits" / f"split.rc2.{split}.json").write_text(
                    json.dumps({split: f"{split}/{split}.png"}))
                row = {"pairid": split, "reference": split, "caption": "change", "img_set": {"members": [split]}}
                if split != "test1":
                    row["target_hard"] = split
                (root / "captions" / f"cap.rc2.{split}.json").write_text(json.dumps([row]))
            (root / "unrelated.zip").write_bytes(b"must not upload")
            target = Path(directory) / "cirr_dataset"
            with patch.object(DatasetSplitGuard, "assert_no_eval_overlap"):
                archive = build_dataset(target, root)
                loaded = CIRRDataset(target / "CIRR", split="train", for_training=True)
            self.assertEqual([q.query_id for q in loaded.queries], ["train"])
            manifest = verify_component(target, "cirr-dataset")
            self.assertEqual(set(manifest["splits"]), {"train", "val", "test1"})
            self.assertFalse(manifest["splits"]["test1"]["has_target_labels"])
            with zipfile.ZipFile(archive) as stream:
                self.assertNotIn("CIRR/unrelated.zip", stream.namelist())
                self.assertIn("CIRR/val/val.png", stream.namelist())

    def test_direct_and_zipped_components_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            payload = base / "source/cirr_runtime"
            payload.mkdir(parents=True)
            (payload / "file.txt").write_text("asset")
            archive = finish_component(payload, "cirr-runtime", {})
            # Source root outside inputs; simulate a Kaggle Dataset storing an unextracted ZIP.
            inputs = base / "inputs"
            inputs.mkdir()
            (inputs / archive.name).write_bytes(archive.read_bytes())
            located = locate_component(inputs, base / "working", "cirr-runtime")
            verify_component(located, "cirr-runtime")
            self.assertEqual(located, locate_component(inputs, base / "working", "cirr-runtime"))
            (located / "file.txt").write_text("corrupt")
            with self.assertRaises(ValueError):
                verify_component(located, "cirr-runtime")
            with self.assertRaises(ValueError):
                locate_component(inputs, base / "working", "cirr-dataset")

    def test_unsafe_archive_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("normal.txt", "normal")
                stream.writestr("../escape", "bad")
            with self.assertRaises(ValueError):
                safe_extract(archive, root / "extracted")
            self.assertFalse((root / "extracted").exists())

    def test_discovery_ignores_competition_payload_and_handles_modern_mounts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            inputs = base / "inputs"
            competition = inputs / "generalist-gaming-agent"
            competition.mkdir(parents=True)
            payload = inputs / "datasets/owner/arbitrary-dataset-name/versions/1"
            payload.mkdir(parents=True)
            (payload / "file.txt").write_text("code")
            finish_component(payload, "cirr-code", {})
            original = Path.iterdir

            def bounded_iterdir(path: Path):
                if path == competition or competition in path.parents:
                    raise AssertionError("Must not list files inside the competition")
                return original(path)

            with patch.object(Path, "rglob", side_effect=AssertionError("No recursive scans")), \
                 patch.object(Path, "iterdir", bounded_iterdir):
                self.assertEqual(locate_component(inputs, base / "work", "cirr-code"), payload)

    def test_identical_zip_and_extracted_mount_are_one_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mount = root / "input/cirr_code"
            mount.mkdir(parents=True)
            (mount / "file.txt").write_text("asset")
            archive = finish_component(mount, "cirr-code", {})
            (mount / "cirr_code.zip").write_bytes(archive.read_bytes())
            self.assertEqual(locate_component(root / "input", root / "work", "cirr-code"), mount)

    def test_code_update_needs_no_dataset_or_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "cirr_code"
            archive = build_code(target)
            manifest = verify_component(target, "cirr-code")
            self.assertEqual(manifest["training_data_split"], "train")
            self.assertEqual(manifest["teacher_entrypoint"], "scripts/benchmark_cirr_teacher.py")
            with zipfile.ZipFile(archive) as stream:
                names = stream.namelist()
                self.assertIn("scripts/run_retrieval.py", names)
                self.assertFalse(any(n.startswith(("CIRR/", "models/", "wheels/")) for n in names))

