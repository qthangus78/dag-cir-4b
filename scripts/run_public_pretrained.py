"""Full public-phase pretrained inference and separately audited Codabench exports."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'kaggle')]

import numpy as np
import yaml

from benchmark_candidate_pools import file_sha, inputs, model_audit
from pipeline_lab.assets import resolve_snapshot
from pipeline_lab.candidate_pools import shared_rows, validate_config
from pipeline_lab.progress import run_streamed
from pipeline_lab.public_phase import checked_experiment, checked_export, fuse, validate_origin
from pipeline_lab.run import audit_specs, read, rerank_mixed, save, sync, verify_source
from src.data.schemas import QueryPrediction, RelevanceJudgment
from src.evaluation.metrics import evaluate_predictions
from src.models.param_auditor import PipelineComplianceAuditor


def profile_config(path: Path, name: str) -> dict[str, Any]:
    catalog = yaml.safe_load(path.read_text(encoding='utf-8'))
    spec = catalog['experiments'][name]
    cfg = {k: copy.deepcopy(v) for k, v in catalog.items() if k not in {'models', 'experiments'}}
    cfg.update(models={n: catalog['models'][n] for n in spec['models']}, candidate_arms=spec['candidate_arms'],
               stage1_exports=spec['stage1_exports'], experiment=name,
               pipelines={n: [n] for n in spec['models']}, profiles={'public_t4': {'dtype': 'float16', 'gpu_memory_gib': [14, 14]}})
    validate_config(cfg)
    audit_specs(cfg, list(cfg['models'])).verify_all()
    if cfg['query_limit'] != 0 or not cfg['require_full_val']:
        raise ValueError('Public submissions require the full frozen phase')
    return cfg


def verify_inputs(out: Path, data: Path) -> tuple[dict[str, Any], Any, list[Any], dict[str, Any]]:
    receipt = read(out / 'input_receipt.json')
    for name, expected in receipt['sha256'].items():
        if file_sha(out / name) != expected:
            raise ValueError(f'Public inputs changed: {name}')
    return inputs(out, data)


def score_devices(cfg: dict[str, Any]) -> list[str]:
    devices = cfg.get('score_devices', ['0', '1'])
    if (not isinstance(devices, list) or not 1 <= len(devices) <= 2
            or len(set(devices)) != len(devices)
            or any(not isinstance(d, str) or not d.isdigit() for d in devices)):
        raise ValueError('Need one or two distinct physical CUDA devices')
    return devices


def shard_positions(count: int, shard: int, total: int) -> list[int]:
    if total not in (1, 2) or not 0 <= shard < total or count < total:
        raise ValueError('Invalid public query shard')
    return list(range(shard, count, total))


def score_worker(args: Any) -> None:
    if any((args.output_dir / n).exists() for n in (f'public_shard{args.shard}.json', f'public_shard{args.shard}.rerank_progress.jsonl',
                                                   f'public_shard{args.shard}.batch_calibration.json')):
        raise FileExistsError('Do not overwrite scored or partial public results')
    from src.models.reranker import CrossModalReranker
    cfg, ds, queries, arms = verify_inputs(args.output_dir, args.data_dir)
    required = shared_rows(arms)
    positions = shard_positions(len(queries), args.shard, len(score_devices(cfg)))
    queries, rows = [queries[i] for i in positions], [required[i] for i in positions]
    spec = cfg['reranker']
    scorer = CrossModalReranker(resolve_snapshot(spec), dtype=cfg['dtype'], batch_size=spec['batch_size'],
                               allow_fallback=False, min_pixels=spec['min_pixels'], max_pixels=spec['max_pixels'])
    if scorer.using_fallback:
        raise ValueError('Fallback forbidden for public submissions')
    auditor = PipelineComplianceAuditor()
    for name in cfg['models']:
        for component in read(args.output_dir / f'{name}.retrieval.json')['audit']['components']:
            auditor.add_audited_component(component)
    entry = auditor.register_component('reranker', spec['id'], spec['license'], spec['parameters'], scorer.torch_module, cfg['dtype'])
    if entry.param_count != spec['parameters']:
        raise ValueError('Qwen exact parameters differ from the locked model')
    paths = {c.image_id: c.image_path for c in ds.corpus}
    print(f'[warmup] public shard={args.shard}, local HF multimodal forward', flush=True)
    scorer.score_candidates(queries[0].reference_paths, queries[0].modification_text, [paths[rows[0]['ids'][0]]])
    sync()
    _, raw, profiling = rerank_mixed(scorer, queries, rows, paths, cfg, args.output_dir, f'public_shard{args.shard}')
    verify_inputs(args.output_dir, args.data_dir)
    save(args.output_dir / f'public_shard{args.shard}.json', {'rows': raw, 'profiling': profiling,
         'shared_job_audit': auditor.to_dict(), 'reranker_component': auditor.to_dict()['components'][-1],
         'model_mode': {'fallback_mode': False, 'valid_for_submission': False, 'reason': 'Intermediate shared-score cache only'}})


def merge_scores(rows: list[dict[str, Any]], shards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found = {}
    for shard in shards:
        for row in shard['rows']:
            if row['query_id'] in found:
                raise ValueError('Query duplicated across public GPU shards')
            found[row['query_id']] = row
    if set(found) != {r['query_id'] for r in rows}:
        raise ValueError('Incomplete or extra public GPU queries')
    result = []
    for row in rows:
        value = found[row['query_id']]
        if value['ids'] != row['ids']:
            raise ValueError('Candidate mapping changed between GPU shards')
        # Validate all probabilities, even candidates outside a particular final arm.
        p = np.asarray(value['probs'])
        if p.shape != (len(row['ids']),) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError('Invalid HF probabilities')
        result.append(value)
    return result


def local_metrics(cirr: Path, phase_data: Path, predictions: list[QueryPrediction],
                  metadata_receipt: dict[str, Any]) -> dict[str, Any]:
    """Read public CIRR labels only after rankings/export; never used by inference."""
    from src.data.cirr_dataset import CIRRDataset
    names = {'captions/cap.rc2.val.json', 'image_splits/split.rc2.val.json'}
    if set(metadata_receipt) != names:
        raise ValueError('Verified CIRR val label metadata is unavailable')
    for name in names:
        path = cirr / name
        expected = metadata_receipt[name]
        if path.stat().st_size != expected['bytes'] or file_sha(path) != expected['sha256']:
            raise ValueError('CIRR val label metadata changed; local metrics are unavailable')
    ds = CIRRDataset(cirr, split='val', for_training=False)
    public = read(phase_data / 'queries.json')
    original = {q.query_id: q for q in ds.queries}
    qrels = {}
    for q in public:
        raw_id = q['query_id'].removeprefix('cirr:val:q:')
        actual = original[raw_id]
        if (q['modification_text'] != actual.modification_text
                or q['reference_ids'] != ['cirr:img:' + r for r in actual.reference_ids]):
            raise ValueError('Local CIRR labels do not match this public phase')
        source = ds.qrels[raw_id]
        qrels[q['query_id']] = RelevanceJudgment(q['query_id'], {'cirr:img:' + i for i in source.positive_ids},
                                                {'cirr:img:' + i for i in source.hard_negative_ids})
    return {'origin': 'Local CIRR val annotations, post-inference; NOT a Codabench score',
            'metrics': evaluate_predictions(predictions, qrels)}


def all_phases(args: Any) -> None:
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    origin = read(args.origin)
    run_mode = cfg.get('run_mode', 'experiment')
    validate_origin(origin, run_mode)
    if origin.get('run_mode', run_mode) != run_mode:
        raise ValueError('Runtime config and embedded source run modes differ')
    if args.output_dir.exists():
        raise FileExistsError('Use a fresh public run; no overwrite/resume')
    log = args.output_dir.with_name(args.output_dir.name + '_retrieve.log')
    started = time.perf_counter()
    command = [sys.executable, '-B', '-u', str(ROOT / 'pipeline_lab/run.py'), '--config', str(args.config),
               '--data-dir', str(args.data_dir), '--output-dir', str(args.output_dir), '--retrieve-only',
               '--pipelines', *cfg['pipelines']]
    if run_streamed(command, log, ROOT):
        raise RuntimeError('Public retrieval failed; preserve partial results')
    out = args.output_dir
    # Extend the frozen source receipt to this entry point, bootstrap and exporter helpers.
    provenance = read(out / 'provenance.json')
    for relative in ('scripts/run_public_pretrained.py', 'scripts/benchmark_candidate_pools.py',
                     'kaggle/shared/public_pretrained_runtime.py', 'pipeline_lab/public_phase.py'):
        source = ROOT / relative
        target = out / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        provenance['source_sha256'][relative] = file_sha(source)
    offline_source = ROOT / 'kaggle/shared/public_rtx6000_runtime.py'
    if offline_source.is_file():
        relative = offline_source.relative_to(ROOT).as_posix()
        target = out / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(offline_source.read_bytes())
        provenance['source_sha256'][relative] = file_sha(offline_source)
    provenance['embedded_origin'] = origin
    save(out / 'provenance.json', provenance)
    cfg, ds, queries, arms = inputs(out, args.data_dir)
    for name in cfg['models']:
        audit = read(out / f'{name}.retrieval.json')['audit']
        if (audit['total_parameters'] != cfg['models'][name]['parameters']
                or any(c['counted_mode'] != 'exact_pytorch' for c in audit['components'])):
            raise ValueError('Backbone exact parameter count differs from the locked declaration')
    phase = read(args.phase_receipt)
    if set(phase['query_ids']) != {q.query_id for q in queries} or set(phase['gallery_ids']) != {c.image_id for c in ds.corpus}:
        raise ValueError('Retrieved public inventory differs from independent phase receipt')
    save(out / 'public_phase.json', phase)
    save(out / 'comparison.json', {'complete': False, 'codabench_score': None})
    names = ['suite.yaml', 'selection.json', 'public_phase.json'] + [f'{n}.retrieval.json' for n in cfg['models']]
    save(out / 'input_receipt.json', {'sha256': {n: file_sha(out / n) for n in names}})
    devices = score_devices(cfg)
    def launch(shard: int) -> None:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[shard])
        cmd = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--phase', 'score', '--shard', str(shard),
               '--data-dir', str(args.data_dir), '--output-dir', str(out)]
        if run_streamed(cmd, out / f'public_gpu{shard}.log', ROOT, env):
            raise RuntimeError(f'Public GPU{shard} failed; no complete submission comparison')
    rerank_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        list(executor.map(launch, range(len(devices))))
    rerank_wall = time.perf_counter() - rerank_started
    cfg, _, _, arms = verify_inputs(out, args.data_dir)
    shards = [read(out / f'public_shard{s}.json') for s in range(len(devices))]
    if any(s['reranker_component'] != shards[0]['reranker_component'] for s in shards):
        raise ValueError('GPU reranker audits differ')
    raw = merge_scores(shared_rows(arms), shards)
    save(out / 'shared_pair_scores.json', {'rows': raw})
    exports = []
    local_reports = {}
    for name, rows in arms.items():
        methods = [('qwen', cfg['fusion_alpha'])]
        if name in cfg['stage1_exports']:
            methods.insert(0, ('native', 0.0))
        for suffix, alpha in methods:
            predictions = fuse(rows, raw, alpha, cfg['output_k'])
            audit = model_audit(out, cfg['candidate_arms'][name]['models'], shards[0]['reranker_component'] if alpha else None)
            run_config = {**origin, 'method': f'{cfg["experiment"]}_{name}_{suffix}', 'alpha': alpha,
                          'config_sha256': file_sha(out / 'suite.yaml'), 'full_public': True,
                          'config_path': str(out / 'suite.yaml'), 'top_k': cfg['output_k'],
                          'data_dir': str(args.data_dir), 'dtype': cfg['dtype'],
                          'source_sha256': provenance['source_sha256']}
            run_config['run_mode'] = run_mode
            folder = 'methods' if run_mode == 'experiment' else 'submissions'
            writer = checked_experiment if run_mode == 'experiment' else checked_export
            exported = writer(predictions, phase, audit, run_config, out / folder / f'{name}_{suffix}')
            exported.update(method=run_config['method'], audit=audit)
            exports.append(exported)
            # This optional metric is diagnostic and cannot modify any prediction.
            try:
                local_reports[run_config['method']] = local_metrics(
                    args.cirr_root, args.data_dir, predictions, phase.get('local_eval_metadata', {}))
            except (FileNotFoundError, KeyError, ValueError) as error:
                local_reports[run_config['method']] = {'available': False, 'reason': str(error)}
    verify_inputs(out, args.data_dir)
    save(out / 'local_public_metrics.json', local_reports)
    save(out / 'comparison.json', {'complete': True, 'exports': exports, 'query_count': len(queries),
         'run_mode': run_mode, 'model_mode': {'fallback_mode': False, 'valid_for_submission': run_mode == 'submission'},
         'codabench_score': None, 'score_note': 'Official scores require captain upload; local metrics are separate',
         'unique_scored_pairs': sum(len(r['ids']) for r in raw),
         'independent_arm_pairs': sum(len(r['ids']) for rows in arms.values() for r in rows),
         'shared_job_audit': shards[0]['shared_job_audit'], 'gpu_shards': [s['profiling'] for s in shards],
         'score_devices': devices, 'rerank_phase_seconds_including_load_warmup_calibration': rerank_wall,
         'concurrent_rerank_phase_seconds_including_load_warmup_calibration': rerank_wall,
         'retrieval_through_export_wall_seconds': time.perf_counter() - started,
         'indexing': {n: {k: read(out / f'{n}.retrieval.json')[k] for k in ('indexing_seconds', 'profiling')} for n in cfg['models']},
         'limitations': f'{cfg["dtype"]}, raw public captions, per-pool minmax; no head/gate/clone penalty. '
                        'Shared timings are not per-arm serial serving latency. No train/fine-tune. No private-test claim.'})
    output_label = 'method results (no submission ZIP)' if run_mode == 'experiment' else 'checked submission ZIPs'
    print(f'[complete] {len(exports)} public {output_label}; no automatic upload', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['all', 'score'], default='all')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--phase-receipt', type=Path)
    parser.add_argument('--origin', type=Path)
    parser.add_argument('--cirr-root', type=Path)
    parser.add_argument('--shard', type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    if args.phase == 'score':
        score_worker(args)
    else:
        if any(v is None for v in (args.config, args.phase_receipt, args.origin, args.cirr_root)):
            parser.error('Full public run requires config, phase receipt, origin and CIRR root')
        all_phases(args)


if __name__ == '__main__':
    main()
