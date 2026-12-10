from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_teacher_notebooks import notebook
from teacher_notebook_runtime import find_model, install_overlay, preflight, results_zip, run_benchmark
from prepare_teacher_dependencies import validate_wheels


class TestTeacherNotebooks(unittest.TestCase):
    def test_independent_audit_notebook_cannot_subset_manifest(self) -> None:
        path = ROOT / 'kaggle/cirr_teacher_group_audit_rtx6000.ipynb'
        nb = json.loads(path.read_text(encoding='utf-8'))
        settings = ''.join(nb['cells'][1]['source'])
        self.assertIn("configs/teacher_group_audit.yaml", settings)
        self.assertIn('LIMIT_QUERIES = None', settings)
        for item in nb['cells']:
            if item['cell_type']=='code': compile(''.join(item['source']),path.name,'exec')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch('teacher_notebook_runtime.run_monitored') as run:
                run_benchmark(root,root,root,'rtx6000_32b_bf16',None,root/'out',root,{},'configs/teacher_group_audit.yaml')
                self.assertNotIn('--limit-queries',run.call_args.args[0])

    def test_selected_config_reaches_preflight_and_benchmark_workers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "preflight.json").write_text("{}")
            config = "configs/offline_teacher_benchmark_v2.yaml"
            with patch("teacher_notebook_runtime.run_monitored") as run:
                preflight(root, "rtx6000_32b_bf16", {}, root, config)
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("--config") + 1], str(root / config))
                run_benchmark(root, root, root, "rtx6000_32b_bf16", 32, root / "output", root, {}, config)
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("--config") + 1], str(root / config))

    def test_both_generated_notebooks_compile_and_embed_current_bootstrap(self) -> None:
        for offline, name in ((True, "cirr_teacher_rtx6000_offline.ipynb"), (False, "cirr_teacher_t4x2_online.ipynb")):
            generated = notebook(offline)
            saved = json.loads((ROOT / "kaggle" / name).read_text(encoding="utf-8"))
            self.assertEqual(generated, saved)
            for item in generated["cells"]:
                if item["cell_type"] == "code":
                    compile("".join(item["source"]), name, "exec")
            bootstrap = "".join(generated["cells"][3]["source"])
            self.assertTrue(bootstrap.startswith((ROOT / "kaggle/offline_assets.py").read_text(encoding="utf-8")))

    def test_model_discovery_modern_mounts_is_shallow_and_rejects_wrong_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            model = inputs / "datasets/bao/teacher32/model"
            model.mkdir(parents=True)
            marker = model / "teacher_snapshot.json"
            marker.write_text(json.dumps({"model": "Qwen/32"}))
            forbidden = inputs / "competitions"
            forbidden.mkdir()
            original = Path.iterdir
            def guarded(path: Path):
                if path == forbidden or path == model:
                    raise AssertionError("Discovery must not enumerate competition/model payload")
                return original(path)
            with patch.object(Path, "iterdir", guarded):
                self.assertEqual(find_model(inputs, "Qwen/32"), model.resolve())
            with self.assertRaises(FileNotFoundError):
                find_model(inputs, "Qwen/wrong")
            self.assertEqual(find_model(inputs, "Qwen/32", str(model)), model.resolve())

    def test_results_archive_excludes_surrounding_weights(self) -> None:
        import zipfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, logs = root / "run", root / "run_logs"
            output.mkdir()
            logs.mkdir()
            (output / "quality_report.json").write_text("{}")
            (logs / "console.log").write_text("OK")
            (root / "weights.safetensors").write_bytes(b"do not copy")
            with zipfile.ZipFile(results_zip(output, logs)) as stream:
                self.assertEqual(set(stream.namelist()), {"run/quality_report.json", "run_logs/console.log"})

    def test_offline_overlay_uses_local_wheels_without_replacing_system_torch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            code = root / "code"
            (code / "kaggle").mkdir(parents=True)
            lock = code / "kaggle/teacher-requirements.txt"
            lock.write_text("transformers==5.26.0\n")
            wheels = root / f"deps/wheels/cp{sys.version_info.major}{sys.version_info.minor}"
            wheels.mkdir(parents=True)
            (wheels / "requirements.txt").write_bytes(lock.read_bytes())
            def fake_install(command, env, logs):
                Path(command[command.index("--target") + 1]).mkdir(parents=True)
            with patch("teacher_notebook_runtime.locate_component", return_value=root / "deps"), \
                 patch("teacher_notebook_runtime.verify_component"), \
                 patch("teacher_notebook_runtime.run_monitored", side_effect=fake_install) as run:
                env = install_overlay(code, root / "inputs", root / "work", True, root / "logs")
                command = run.call_args.args[0]
                self.assertIn("--no-index", command)
                self.assertIn("--no-deps", command)
                self.assertIn("--target", command)
                self.assertNotIn("torch", command)
                self.assertEqual(env["HF_HUB_OFFLINE"], "1")
                self.assertTrue(env["PYTHONPATH"].startswith(str(root / "work/teacher_packages")))
                # Reusing a completed overlay must not invoke pip again.
                install_overlay(code, root / "inputs", root / "work", True, root / "logs")
                self.assertEqual(run.call_count, 1)

    def test_dependency_validator_detects_missing_dependency_and_torch(self) -> None:
        import zipfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def wheel(name: str, requires: str = "") -> None:
                with zipfile.ZipFile(root / f"{name}-1.0-py3-none-any.whl", "w") as stream:
                    stream.writestr(f"{name}-1.0.dist-info/METADATA",
                                    f"Name: {name}\nVersion: 1.0\n" + requires)
            wheel("sample", "Requires-Dist: missing>=1\n")
            with self.assertRaises(ValueError):
                validate_wheels(root, "3.13")
            wheel("missing")
            validate_wheels(root, "3.13")
            wheel("torch")
            with self.assertRaises(ValueError):
                validate_wheels(root, "3.13")


if __name__ == "__main__":
    unittest.main()
