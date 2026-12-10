"""Prepare Linux wheels for offline teacher notebooks without downloading PyTorch."""
from __future__ import annotations

import argparse
import email
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from package_kaggle_components import finish_component


def validate_wheels(folder: Path, python_version: str) -> None:
    """Check wheel dependency closure under Linux markers, excluding system torch."""
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version
    distributions = {}
    for wheel in folder.glob("*.whl"):
        with zipfile.ZipFile(wheel) as stream:
            metadata = email.message_from_bytes(stream.read(next(
                n for n in stream.namelist() if n.endswith(".dist-info/METADATA"))))
        name = canonicalize_name(metadata["Name"])
        if name in {"torch", "torchvision", "torchaudio", "bitsandbytes"} or name.startswith("nvidia-"):
            raise ValueError(f"System GPU package must not be bundled: {name}")
        if name in distributions:
            raise ValueError(f"Duplicate wheel: {name}")
        distributions[name] = metadata
    environment = {**default_environment(), "sys_platform": "linux", "platform_system": "Linux",
                   "platform_machine": "x86_64", "python_version": python_version,
                   "python_full_version": python_version + ".0", "extra": ""}
    for metadata in distributions.values():
        for value in metadata.get_all("Requires-Dist", []):
            req = Requirement(value)
            if req.marker and not req.marker.evaluate(environment):
                continue
            name = canonicalize_name(req.name)
            if name == "torch":
                continue
            if name not in distributions or Version(distributions[name]["Version"]) not in req.specifier:
                raise ValueError(f"Unmet Linux wheel dependency: {metadata['Name']} -> {req}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/kaggle_teacher_assets/teacher_deps")
    parser.add_argument("--reuse", type=Path, default=ROOT / "outputs/kaggle_components/cirr_runtime/wheels")
    args = parser.parse_args()
    from packaging.requirements import Requirement
    from packaging.utils import parse_wheel_filename, canonicalize_name
    lock = ROOT / "kaggle/teacher-requirements.txt"
    requirements = [line.strip() for line in lock.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")]
    pins = {canonicalize_name(Requirement(line).name): Requirement(line).specifier for line in requirements}
    if (args.output_dir / "component_manifest.json").exists():
        raise FileExistsError("Dependency component already complete; use a new output directory")
    for version in ("3.11", "3.12", "3.13"):
        tag = "cp" + version.replace(".", "")
        folder = args.output_dir / "wheels" / tag
        folder.mkdir(parents=True, exist_ok=True)
        for wheel in (args.reuse / tag).glob("*.whl"):
            name, found_version, _, _ = parse_wheel_filename(wheel.name)
            if name in pins and found_version in pins[name] and not (folder / wheel.name).exists():
                shutil.copyfile(wheel, folder / wheel.name)
        found = {parse_wheel_filename(p.name)[0] for p in folder.glob("*.whl")}
        missing = [line for line in requirements if canonicalize_name(Requirement(line).name) not in found]
        if missing:
            command = [sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--no-deps",
                       "--python-version", version, "--implementation", "cp", "--abi", tag,
                       "--abi", "abi3", "--abi", "none", "--dest", str(folder)]
            for platform in ("manylinux_2_28_x86_64", "manylinux2014_x86_64", "manylinux_2_17_x86_64",
                             "manylinux2010_x86_64", "manylinux1_x86_64"):
                command += ["--platform", platform]
            subprocess.run(command + missing, check=True)
        shutil.copyfile(lock, folder / "requirements.txt")
        validate_wheels(folder, version)
        print(f"[wheels] {tag}: dependency closure PASS", flush=True)
    shutil.copyfile(lock, args.output_dir / "requirements.txt")
    finish_component(args.output_dir, "teacher-deps", {"python_versions": ["3.11", "3.12", "3.13"],
                     "platform": "Linux x86_64", "torch_included": False, "scope": "offline_data_preparation"})


if __name__ == "__main__":
    main()
