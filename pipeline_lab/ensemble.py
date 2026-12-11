"""Controlled BGE versus BGE+Clipstral experiment; optional one worker per GPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline_lab.progress import run_streamed
from pipeline_lab.run import read, save, verify_source


def validate_results(out: Path, names: list[str]) -> dict[str, Any]:
    selection = read(out / 'selection.json')
    cfg = read_yaml(out / 'suite.yaml')
    results = []
    expected = selection['query_ids']
    for name in names:
        result = read(out / f'{name}.result.json')
        if result['query_ids'] != expected or [p['query_id'] for p in result['predictions']] != expected:
            raise ValueError('Missing or reordered query results')
        if result['model_mode']['fallback_mode'] or result['model_mode']['valid_for_submission']:
            raise ValueError('Expected strict validation-only model mode')
        if (not result['audit']['compliant'] or result['audit']['total_parameters'] > 4_000_000_000
                or any(c['counted_mode'] != 'exact_pytorch' for c in result['audit']['components'])):
            raise ValueError('Expected exact model audits within 4B')
        for raw, pred in zip(result['rerank_scores'], result['predictions'], strict=True):
            probabilities = np.asarray(raw['probs'])
            if (raw['query_id'] != pred['query_id'] or len(pred['ranked_image_ids']) != cfg['pool_size']
                    or len(set(pred['ranked_image_ids'])) != cfg['pool_size']
                    or set(raw['ids']) != set(pred['ranked_image_ids'])
                    or len(raw['ids']) != cfg['pool_size'] or probabilities.shape != (cfg['pool_size'],)
                    or not np.isfinite(probabilities).all()
                    or (probabilities < 0).any() or (probabilities > 1).any()):
                raise ValueError('Invalid full-pool rerank output')
        results.append({key: result[key] for key in
                        ('pipeline', 'metrics', 'stage1_metrics', 'audit', 'model_mode')})
    return {'complete': True, 'protocol': 'same queries/gallery; Top50 each; fixed alpha; no training',
            'query_count': len(expected), 'dtype': cfg['dtype'],
            'model_mode': {'fallback_mode': False, 'valid_for_submission': False},
            'results': results, 'not_evidence_of_pinpoint_quality': True,
            'latency_note': 'Concurrent T4 workers are not serial serving latency measurements'}


def read_yaml(path: Path) -> dict[str, Any]:
    import yaml
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def run(config: Path, data: Path, output: Path, logs: Path, devices: list[str]) -> None:
    if len(devices) not in (1, 2) or len(set(devices)) != len(devices):
        raise ValueError('Use one GPU or two distinct GPU IDs')
    logs.mkdir(parents=True, exist_ok=True)
    names = ['bge', 'bge_clipstral']
    # Reuse the existing strict loader, frozen selection, source snapshots and exact audits.
    command = [sys.executable, '-B', '-u', str(ROOT / 'pipeline_lab/run.py'),
               '--config', str(config), '--data-dir', str(data), '--output-dir', str(output),
               '--pipelines', *names, '--retrieve-only']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[0])
    if run_streamed(command, logs / 'retrieve.log', ROOT, env):
        raise RuntimeError('Retrieval failed; see retrieve.log')
    started = time.perf_counter()

    def rerank(index: int, name: str) -> tuple[str, int]:
        device = devices[index % len(devices)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        print(f'[phase] START rerank={name} physical_GPU={device}', flush=True)
        cmd = [sys.executable, '-B', '-u', str(ROOT / 'pipeline_lab/run.py'),
               '--worker', 'rerank', '--name', name, '--output-dir', str(output)]
        code = run_streamed(cmd, logs / f'{name}.rerank.log', ROOT, env)
        print(f'[phase] END rerank={name} exit={code}', flush=True)
        return name, code

    if len(devices) == 2:
        # Threads only orchestrate isolated processes; each process sees one GPU.
        with ThreadPoolExecutor(max_workers=2) as executor:
            statuses = dict(executor.map(lambda pair: rerank(*pair), enumerate(names)))
    else:
        statuses = dict(rerank(index, name) for index, name in enumerate(names))
    save(output / 'ensemble_status.json', statuses)
    if any(statuses.values()):
        save(output / 'comparison.json', {'complete': False, 'status': statuses,
                                          'model_mode': {'valid_for_submission': False}})
        raise RuntimeError('Incomplete controlled experiment; download partial logs')
    verify_source(output)
    comparison = validate_results(output, names)
    comparison.update(rerank_group_wall_seconds=time.perf_counter() - started,
                      devices=devices, execution='concurrent' if len(devices) == 2 else 'sequential')
    save(output / 'comparison.json', comparison)
    print(json.dumps(comparison, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--devices', nargs='+', required=True)
    args = parser.parse_args()
    run(args.config, args.data_dir, args.output_dir, args.logs, args.devices)


if __name__ == '__main__':
    main()
