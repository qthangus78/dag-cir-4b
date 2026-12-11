"""Package existing pinned Clipstral weights and Linux OpenCV wheels for offline Kaggle."""
from __future__ import annotations

import argparse
import email
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from package_kaggle_components import finish_component, file_hash


def validate_extra_wheels(folder: Path, version: str) -> None:
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.version import Version
    from packaging.utils import parse_wheel_filename
    wheels = list(folder.glob('*.whl'))
    if len(wheels) != 1:
        raise ValueError('Expected exactly the pinned OpenCV Linux wheel')
    tags = parse_wheel_filename(wheels[0].name)[3]
    if not any(tag.platform.startswith('manylinux') and tag.platform.endswith('x86_64')
               and tag.abi == 'abi3' and tag.interpreter == 'cp37' for tag in tags):
        raise ValueError('Expected the CPython 3.7+ ABI3 Linux x86_64 OpenCV wheel')
    with zipfile.ZipFile(wheels[0]) as stream:
        metadata = email.message_from_bytes(stream.read(next(
            name for name in stream.namelist() if name.endswith('.dist-info/METADATA'))))
    if metadata['Name'] != 'opencv-python-headless' or metadata['Version'] != '4.12.0.88':
        raise ValueError('Wrong OpenCV distribution/version')
    environment = dict(default_environment(), python_version=version, python_full_version=version + '.0',
                       sys_platform='linux', platform_system='Linux', platform_machine='x86_64', extra='')
    for value in metadata.get_all('Requires-Dist', []):
        req = Requirement(value)
        if req.marker and not req.marker.evaluate(environment):
            continue
        if req.name.lower() != 'numpy' or Version('2.2.6') not in req.specifier:
            raise ValueError(f'Extra dependency not satisfied by the existing overlay: {req}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True, help='Existing pinned HF snapshot; no weight downloads')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--wheel-dir', type=Path, help='Existing cp311/cp312/cp313 wheel directories')
    parser.add_argument('--download-wheels', action='store_true', help='Download small CPU Linux wheels only')
    args = parser.parse_args()
    import yaml
    spec = yaml.safe_load((ROOT / 'configs/kaggle/ensemble_rtx6000.yaml').read_text())['models']['clipstral']
    if args.model_dir.name != spec['revision'] or not (args.model_dir / 'model.safetensors').is_file():
        parser.error('Use the existing pinned Clipstral snapshot directory ending in its revision hash')
    folder = args.output_dir / 'cirr_ensemble_extra'
    if folder.exists() or folder.with_suffix('.zip').exists():
        parser.error('Output exists; choose a NEW output directory to preserve original assets')
    for version in ('3.11', '3.12', '3.13'):
        tag = 'cp' + version.replace('.', '')
        wheels = folder / 'wheels' / tag
        wheels.mkdir(parents=True)
        if args.wheel_dir:
            for source in (args.wheel_dir / tag).glob('opencv_python_headless-*.whl'):
                shutil.copyfile(source, wheels / source.name)
        if not list(wheels.glob('*.whl')) and args.download_wheels:
            subprocess.run([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:', '--no-deps',
                '--platform', 'manylinux2014_x86_64', '--python-version', version,
                '--dest', str(wheels), '-r', str(ROOT / 'kaggle/shared/ensemble-extra-requirements.txt')], check=True)
        validate_extra_wheels(wheels, version)
    dest = folder / 'models/clipstral'
    dest.mkdir(parents=True)
    for source in sorted(args.model_dir.iterdir()):
        if source.is_file() and (source.suffix in {'.json', '.py', '.safetensors', '.md'} or source.name == 'LICENSE'):
            print(f'[package] {source.name} ({source.stat().st_size / 2**20:.1f} MiB)', flush=True)
            shutil.copyfile(source, dest / source.name)
    shutil.copyfile(ROOT / 'kaggle/shared/ensemble-extra-requirements.txt', folder / 'requirements.txt')
    finish_component(folder, 'cirr-ensemble-extra', {
        'models': {'clipstral': {'repo': spec['id'], 'revision': spec['revision'],
                               'files': {p.name: file_hash(p) for p in dest.iterdir() if p.is_file()}}},
        'python_versions': ['3.11', '3.12', '3.13'], 'platform': 'Linux x86_64',
        'torch_included': False, 'numpy_from_teacher_deps': '2.2.6', 'weights_downloaded': False})


if __name__ == '__main__':
    main()
