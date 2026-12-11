"""CIRR candidate-pool controls: one HF score per pair, many CPU-only fusion replays."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from pipeline_lab.candidate_pools import build_arms, replay, shared_rows, validate_config
from pipeline_lab.progress import run_streamed
from pipeline_lab.run import load_data, read, rerank_mixed, save, sync, verify_dataset, verify_source
from pipeline_lab.assets import resolve_snapshot
from src.data.schemas import DatasetSplitGuard
from src.models.param_auditor import PipelineComplianceAuditor


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inputs(out: Path, data: Path) -> tuple[dict[str, Any], Any, list[Any], dict[str, Any]]:
    verify_source(out)
    cfg = yaml.safe_load((out / 'suite.yaml').read_text(encoding='utf-8'))
    validate_config(cfg)
    selection = read(out / 'selection.json')
    if Path(selection['data_dir']).resolve() != data.resolve():
        raise ValueError('Data path differs from frozen retrieval')
    ds = load_data(data)
    verify_dataset(ds, selection['dataset_sha256'])
    by_id = {q.query_id: q for q in ds.queries}
    queries = [by_id[qid] for qid in selection['query_ids']]
    retrieval = {name: read(out / f'{name}.retrieval.json')['rows'] for name in cfg['models']}
    for rows in retrieval.values():
        if [r['query_id'] for r in rows] != selection['query_ids']:
            raise ValueError('Retrieval query selection differs')
    arms = build_arms(cfg, retrieval)
    gallery = {c.image_id for c in ds.corpus}
    for rows in arms.values():
        for q, row in zip(queries, rows, strict=True):
            if not set(row['ids']) <= gallery or set(row['ids']) & set(q.reference_ids):
                raise ValueError('Invalid gallery candidate or returned reference')
    return cfg, ds, queries, arms


def model_audit(out: Path, models: list[str], reranker_component: dict[str, Any] | None) -> dict[str, Any]:
    auditor = PipelineComplianceAuditor()
    for name in models:
        for component in read(out / f'{name}.retrieval.json')['audit']['components']:
            if component['counted_mode'] != 'exact_pytorch':
                raise ValueError('Backbone audit must be exact')
            auditor.add_audited_component(component)
    if reranker_component is not None:
        auditor.add_audited_component(reranker_component)
    return auditor.to_dict()


def score(out: Path, data: Path) -> None:
    from src.models.reranker import CrossModalReranker
    cfg, ds, queries, arms = inputs(out, data)
    if (out / 'shared_pair_scores.json').exists():
        raise FileExistsError('Do not overwrite a measured score cache')
    rows = shared_rows(arms)
    spec = cfg['reranker']
    print(f'[load] Qwen HF, shared unique candidate pairs across {len(arms)} arms', flush=True)
    reranker = CrossModalReranker(resolve_snapshot(spec), dtype=cfg['dtype'], batch_size=spec['batch_size'],
                                 allow_fallback=False, min_pixels=spec['min_pixels'], max_pixels=spec['max_pixels'])
    if reranker.using_fallback:
        raise RuntimeError('Fallback forbidden')
    audit = PipelineComplianceAuditor()
    for name in cfg['models']:
        for component in read(out / f'{name}.retrieval.json')['audit']['components']:
            audit.add_audited_component(component)
    audit.register_component('reranker', spec['id'], spec['license'], spec['parameters'],
                             reranker.torch_module, cfg['dtype'])
    paths = {c.image_id: c.image_path for c in ds.corpus}
    print('[warmup] START shared reranker', flush=True)
    reranker.score_candidates(queries[0].reference_paths, queries[0].modification_text, [paths[rows[0]['ids'][0]]])
    sync()
    print('[warmup] COMPLETE; shared scoring begins', flush=True)
    _, raw, profiling = rerank_mixed(reranker, queries, rows, paths, cfg, out, 'shared_pairs')
    verify_source(out)
    cache = {'rows': raw, 'profiling': profiling, 'audit': audit.to_dict(),
             'reranker_component': audit.to_dict()['components'][-1],
             'model_mode': {'fallback_mode': False, 'valid_for_submission': False}}
    save(out / 'shared_pair_scores.json', cache)
    files = ['shared_pair_scores.json', 'selection.json', 'suite.yaml'] + [f'{name}.retrieval.json' for name in cfg['models']]
    save(out / 'score_cache_receipt.json', {'sha256': {name: file_sha(out / name) for name in files}})


def replay_run(out: Path, data: Path) -> None:
    if (out / 'comparison.json').exists():
        raise FileExistsError('Keep original comparison; use existing report or a new run')
    receipt = read(out / 'score_cache_receipt.json')
    for relative, sha in receipt['sha256'].items():
        if file_sha(out / relative) != sha:
            raise ValueError('Measured cache/config/retrieval changed')
    cfg, ds, queries, arms = inputs(out, data)
    cache = read(out / 'shared_pair_scores.json')
    if cache['model_mode']['fallback_mode'] or cache['reranker_component']['counted_mode'] != 'exact_pytorch':
        raise ValueError('Expected measured nonfallback HF cache')
    print('[replay] CPU only; no neural forward; all declared arms/alphas retained', flush=True)
    report = replay(arms, cache['rows'], {q.query_id: ds.qrels[q.query_id] for q in queries}, cfg)
    folder = out / 'replays'
    folder.mkdir(exist_ok=False)
    summaries = []
    values: dict[tuple[str, float], dict[str, Any]] = {}
    for result in report.pop('results'):
        result['audit'] = model_audit(out, cfg['candidate_arms'][result['arm']]['models'],
                                      cache['reranker_component'] if result['alpha'] > 0 else None)
        name = f'{result["arm"]}_alpha{result["alpha"]:g}.json'
        save(folder / name, result)
        if cfg.get('bootstrap_samples'):
            import numpy as np
            from src.training.student_ablation import query_scores
            per_query = [query_scores(p['ranked_image_ids'], ds.qrels[p['query_id']].positive_ids)
                         for p in result['predictions']]
            arrays = {key: np.asarray([r[key] for r in per_query]) for key in per_query[0]}
            values[(result['arm'], result['alpha'])] = arrays
            np.savez(folder / name.replace('.json', '_per_query.npz'), **arrays)
        summaries.append({k: v for k, v in result.items() if k != 'predictions'})
    report.update(results=summaries, query_count=len(queries), full_val=len(queries) == len(ds.queries),
                  shared_scoring=cache['profiling'], shared_job_audit=cache['audit'],
                  indexing={name: {k: read(out / f'{name}.retrieval.json')[k] for k in ('indexing_seconds', 'profiling')}
                            for name in cfg['models']})
    if cfg.get('bootstrap_samples'):
        from src.data.group_holdout import components
        from src.training.native_residual import paired_comparison
        if set(arms) != {'bge50', 'bge100'}:
            raise ValueError('Paired depth confirmation expects exactly BGE50 and BGE100')
        annotations = read(ds.root_dir / 'captions/cap.rc2.val.json')
        groups = components(ds, {c.image_id: file_sha(Path(c.image_path)) for c in ds.corpus},
                            {str(r['pairid']): sorted(r.get('target_soft', {})) for r in annotations})
        selected_groups = [groups[q.reference_ids[0]] for q in queries]
        report['comparisons'] = {f'bge100_vs_bge50_alpha{alpha:g}': paired_comparison(
            [values[('bge50', alpha)]], [values[('bge100', alpha)]], selected_groups,
            cfg['bootstrap_samples'], cfg['bootstrap_seed']) for alpha in cfg['replay_alphas']}
        save(out / 'validation_groups.json', dict(zip([q.query_id for q in queries], selected_groups, strict=True)))
    save(out / 'comparison.json', report)
    print(f'[complete] {len(summaries)} replay results, unique_pairs={report["unique_scored_pairs"]}; '
          f'avoided_duplicate_pairs={report["avoided_duplicate_pairs"]}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['all', 'score', 'replay'], default='all')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/kaggle/candidate_pools_rtx6000.yaml')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    DatasetSplitGuard.assert_trainable('CIRR candidate pool validation only', args.data_dir)
    if args.phase == 'all':
        cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
        validate_config(cfg)
        log = args.output_dir.with_name(args.output_dir.name + '_retrieval.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-B', '-u', str(ROOT / 'pipeline_lab/run.py'),
                   '--config', str(args.config), '--data-dir', str(args.data_dir),
                   '--output-dir', str(args.output_dir), '--pipelines', *cfg['pipelines'], '--retrieve-only']
        if run_streamed(command, log, ROOT):
            raise RuntimeError('Retrieval failed; keep partial logs')
        provenance = read(args.output_dir / 'provenance.json')
        relative = Path(__file__).resolve().relative_to(ROOT).as_posix()
        target = args.output_dir / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(__file__).read_bytes())
        provenance['source_sha256'][relative] = file_sha(Path(__file__))
        save(args.output_dir / 'provenance.json', provenance)
        command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--phase', 'score',
                   '--data-dir', str(args.data_dir), '--output-dir', str(args.output_dir)]
        if run_streamed(command, args.output_dir / 'shared_scoring.log', ROOT):
            raise RuntimeError('Shared scoring failed; download partial logs')
        replay_run(args.output_dir, args.data_dir)
    elif args.phase == 'score':
        score(args.output_dir, args.data_dir)
    else:
        replay_run(args.output_dir, args.data_dir)


if __name__ == '__main__':
    main()
