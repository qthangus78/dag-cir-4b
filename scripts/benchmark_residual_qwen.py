"""Regularized residual versus native Top50 with shared HF scores on two T4s."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import importlib.metadata
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'kaggle')]

import numpy as np
import yaml

import run_native_residual_ablation as stage1
from pipeline_lab.candidate_pools import replay, shared_rows, validate_row
from pipeline_lab.progress import run_streamed, show_progress
from pipeline_lab.run import read, rerank_mixed, save, select_queries, sync, verify_dataset, verify_source
from src.data.cirr_dataset import CIRRDataset
from src.data.group_holdout import file_sha
from src.data.query_normalizer import QueryNormalizer
from src.data.schemas import DatasetSplitGuard
from src.evaluation.profiler import SystemProfiler
from src.models.native_residual_dag import build_native_residual_dag
from src.models.param_auditor import PipelineComplianceAuditor
from src.training.native_residual import compose, paired_comparison
from src.training.student_ablation import query_scores

MODE = {'fallback_mode': False, 'valid_for_submission': False,
        'reason': 'CIRR validation head/reranker experiment; no checkpoint promotion or submission'}


def candidate_rows(scores: np.ndarray, ids: list[str], queries: list[Any], k: int) -> list[dict[str, Any]]:
    if (scores.shape != (len(queries), len(ids)) or len(ids) != len(set(ids))
            or not np.isfinite(scores).all() or not queries):
        raise ValueError('Invalid full-gallery score matrix')
    rows = []
    for q, values in zip(queries, scores, strict=True):
        if not set(q.reference_ids) <= set(ids):
            raise ValueError('Reference missing from feature gallery')
        order = [int(i) for i in np.argsort(-values, kind='stable') if ids[i] not in q.reference_ids][:k]
        row = {'query_id': q.query_id, 'ids': [ids[i] for i in order],
               'scores': [float(values[i]) for i in order]}
        validate_row(row, k)
        rows.append(row)
    return rows


def merge_shards(required: list[dict[str, Any]], shards: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for shard in shards:
        for row in shard:
            if row['query_id'] in found:
                raise ValueError('Duplicate scored query across GPU shards')
            found[row['query_id']] = row
    if set(found) != {r['query_id'] for r in required}:
        raise ValueError('Incomplete/extra GPU shard query coverage')
    result = []
    for row in required:
        scored = found[row['query_id']]
        probs = np.asarray(scored['probs'])
        if (scored['ids'] != row['ids'] or probs.shape != (len(row['ids']),)
                or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any()):
            raise ValueError('GPU shard score mapping or probability mismatch')
        result.append(scored)
    return result


def checked_checkpoint(path: Path, cfg: dict[str, Any], protocol_sha: str,
                       report: dict[str, Any], seed: int) -> dict[str, Any]:
    import torch
    value = torch.load(path, map_location='cpu', weights_only=True)
    if (value['format'] != 'native_residual_dag_v1_experiment_only' or value['config'] != cfg
            or value['arm'] != 'residual_regularized' or value['seed'] != seed
            or value['epoch'] != cfg['epochs'] or value['protocol_sha256'] != protocol_sha
            or value['model_mode']['fallback_mode'] or report['selection'] != 'fixed_final_epoch'
            or not all(x['passed'] for x in report['identity_checks'].values())):
        raise ValueError('Checkpoint does not match fixed regularized training protocol')
    state = value['model_state_dict']
    if (sum(v.numel() for v in state.values()) != cfg['head']['expected_params']
            or any(not torch.isfinite(v).all() for v in state.values())
            or stage1.state_sha(state) != report['final_state_sha256']):
        raise ValueError('Invalid or changed checkpoint tensors')
    return state


def training_args(args: Any, cfg: dict[str, Any]) -> Any:
    return argparse.Namespace(config=ROOT / cfg['training_config'], data_dir=args.data_dir,
                              model_path=args.model_path, output_dir=args.output_dir / 'stage1')


def frozen(out: Path, data: Path) -> tuple[dict[str, Any], dict[str, Any], Any, list[Any]]:
    verify_source(out)
    cfg = yaml.safe_load((out / 'suite.yaml').read_text(encoding='utf-8'))
    train_cfg = stage1.config(ROOT / cfg['training_config'])
    stage1.verify_protocol(out / 'stage1', train_cfg, data)
    receipt = read(out / 'input_receipt.json')
    for relative, expected in receipt['sha256'].items():
        if file_sha(out / relative) != expected:
            raise ValueError(f'Frozen experiment input changed: {relative}')
    selection = read(out / 'selection.json')
    if Path(selection['data_dir']).resolve() != data.resolve():
        raise ValueError('Data path differs from frozen selection')
    ds = CIRRDataset(data, split='val', for_training=False)
    verify_dataset(ds, cfg['expected_dataset_sha256'])
    if len(ds.queries) != cfg['expected_queries'] or len(ds.corpus) != cfg['expected_images']:
        raise ValueError('Wrong full CIRR validation inventory')
    by_id = {q.query_id: q for q in ds.queries}
    normalizer = QueryNormalizer()
    queries = [replace(by_id[qid], modification_text=normalizer.normalize(by_id[qid].modification_text).canonical_text)
               for qid in selection['query_ids']]
    return cfg, train_cfg, ds, queries


def retrieve(args: Any, cfg: dict[str, Any], tr_cfg: dict[str, Any]) -> None:
    """Read cached features/checkpoints in an isolated worker; no backbone rerun."""
    import torch
    out = args.output_dir
    if any((out / name).exists() for name in ('selection.json', 'retrieval.json', 'input_receipt.json', 'shared_pair_scores.json')):
        raise FileExistsError('Keep previous retrieval/score cache; use a fresh run, no resume')
    verify_source(out)
    stage1.verify_protocol(out / 'stage1', tr_cfg, args.data_dir)
    features, metadata, cache = stage1.load_cache(out / 'stage1', 'val', 'cuda')
    ds = CIRRDataset(args.data_dir, split='val', for_training=False)
    verify_dataset(ds, cfg['expected_dataset_sha256'])
    selected = select_queries(ds.queries, cfg['seed'], cfg['query_limit'])
    if len(selected) < 2:
        raise ValueError('Two GPU query sharding requires at least two validation queries')
    indices = {qid: i for i, qid in enumerate(metadata['query_ids'])}
    if metadata['query_ids'] != [q.query_id for q in ds.queries]:
        raise ValueError('Feature/query inventory differs')
    save(out / 'selection.json', {'query_ids': [q.query_id for q in selected],
         'data_dir': str(args.data_dir.resolve()), 'split': 'val', 'normalizer': 'QueryNormalizer.canonical_text',
         'dataset_sha256': cfg['expected_dataset_sha256'], 'corpus_count': len(ds.corpus)})
    arms: dict[str, list[dict[str, Any]]] = {}
    audits = {}
    for seed in [None, *tr_cfg['seeds']]:
        head = None
        name = 'native' if seed is None else f'regularized_seed{seed}'
        auditor = PipelineComplianceAuditor()
        for component in cache['audit']['components']:
            auditor.add_audited_component(component)
        if seed is not None:
            folder = out / 'stage1/residual_regularized'
            report = read(folder / f'seed{seed}.json')
            state = checked_checkpoint(folder / f'seed{seed}_head.pt', tr_cfg,
                                       file_sha(out / 'stage1/protocol.json'), report, seed)
            head = build_native_residual_dag(tr_cfg['backbone']['embed_dim'], tr_cfg['head']['hidden_dim'],
                                           tr_cfg['head']['dropout'], tr_cfg['head']['residual_scale'])
            head.load_state_dict(state, strict=True)
            head = head.cuda().eval()
            auditor.register_component('native_residual_dag', 'Native-Residual-DAG-v1', 'MIT',
                                       tr_cfg['head']['expected_params'], head, 'float32')
        rows = []
        started = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(selected), tr_cfg['eval_batch_size']):
                batch = selected[start:start + tr_cfg['eval_batch_size']]
                idx = torch.tensor([indices[q.query_id] for q in batch], device='cuda')
                vectors, _ = compose(head, features, idx)
                matrix = (vectors @ features['images'].T).cpu().numpy()
                rows += candidate_rows(matrix, metadata['image_ids'], batch, cfg['pool_size'])
                show_progress(f'retrieve-{name}', len(rows), len(selected), started, 'queries')
        arms[name], audits[name] = rows, auditor.to_dict()
        del head
        torch.cuda.empty_cache()
    save(out / 'retrieval.json', {'arms': arms, 'audits': audits, 'model_mode': MODE,
         'timing_scope': 'cached FP32 head composition/full-gallery search; backbone encoding recorded in stage1/cache'})
    stage1.verify_protocol(out / 'stage1', tr_cfg, args.data_dir)


def score_worker(args: Any) -> None:
    if any((args.output_dir / name).exists() for name in
           (f'shard{args.shard}.json', f'shard{args.shard}.rerank_progress.jsonl',
            f'shard{args.shard}.batch_calibration.json',
            'shared_pair_scores.json', 'score_cache_receipt.json')):
        raise FileExistsError('Do not overwrite measured or partial shard scores; start a fresh run')
    from src.models.reranker import CrossModalReranker
    cfg, _, ds, queries = frozen(args.output_dir, args.data_dir)
    arms = read(args.output_dir / 'retrieval.json')['arms']
    required = shared_rows(arms)
    positions = list(range(args.shard, len(required), 2))
    queries = [queries[i] for i in positions]
    rows = [required[i] for i in positions]
    spec = cfg['reranker']
    model = Path(cfg['reranker_path'])
    if model.name != spec['revision']:
        raise ValueError('Reranker snapshot revision differs')
    for name, expected in read(args.output_dir / 'provenance.json')['reranker_snapshot'].items():
        if file_sha(model / name) != expected:
            raise ValueError('Reranker snapshot changed')
    scorer = CrossModalReranker(str(model), dtype=cfg['dtype'], batch_size=spec['batch_size'],
        allow_fallback=False, min_pixels=spec['min_pixels'], max_pixels=spec['max_pixels'])
    if scorer.using_fallback:
        raise ValueError('HF fallback forbidden')
    audit = PipelineComplianceAuditor()
    # Count all three experimental heads once, even though no seed ensemble is served.
    retrieval = read(args.output_dir / 'retrieval.json')
    for c in retrieval['audits']['native']['components']:
        audit.add_audited_component(c)
    for name, measured in retrieval['audits'].items():
        if name != 'native':
            head_component = measured['components'][-1]
            audit.add_audited_component({**head_component, 'role': name})
    audit.register_component('reranker', spec['id'], spec['license'], spec['parameters'], scorer.torch_module, cfg['dtype'])
    if any(c['counted_mode'] != 'exact_pytorch' for c in audit.to_dict()['components']):
        raise ValueError('Expected exact neural parameter counts')
    paths = {c.image_id: c.image_path for c in ds.corpus}
    print(f'[warmup] shard={args.shard} Qwen HF image/query forward', flush=True)
    scorer.score_candidates(queries[0].reference_paths, queries[0].modification_text, [paths[rows[0]['ids'][0]]])
    sync()
    _, raw, profiling = rerank_mixed(scorer, queries, rows, paths, cfg, args.output_dir, f'shard{args.shard}')
    frozen(args.output_dir, args.data_dir)
    save(args.output_dir / f'shard{args.shard}.json', {'rows': raw, 'profiling': profiling,
         'shared_job_audit': audit.to_dict(), 'reranker_component': audit.to_dict()['components'][-1], 'model_mode': MODE})


def summarize(args: Any, cfg: dict[str, Any], train_cfg: dict[str, Any], wall: float) -> None:
    _, _, ds, queries = frozen(args.output_dir, args.data_dir)
    retrieval = read(args.output_dir / 'retrieval.json')
    shards = [read(args.output_dir / f'shard{i}.json') for i in (0, 1)]
    if shards[0]['reranker_component'] != shards[1]['reranker_component']:
        raise ValueError('Reranker audits differ between GPUs')
    raw = merge_shards(shared_rows(retrieval['arms']), [s['rows'] for s in shards])
    save(args.output_dir / 'shared_pair_scores.json', {'rows': raw, 'model_mode': MODE})
    result = replay(retrieval['arms'], raw, {q.query_id: ds.qrels[q.query_id] for q in queries}, cfg)
    folder = args.output_dir / 'replays'
    folder.mkdir()
    summaries = []
    values: dict[tuple[str, float], dict[str, np.ndarray]] = {}
    for row in result.pop('results'):
        auditor = PipelineComplianceAuditor()
        for component in retrieval['audits'][row['arm']]['components']:
            auditor.add_audited_component(component)
        if row['alpha'] > 0:
            auditor.add_audited_component(shards[0]['reranker_component'])
        row['audit'] = auditor.to_dict()
        name = f'{row["arm"]}_alpha{row["alpha"]:g}'
        scores = [query_scores(p['ranked_image_ids'], ds.qrels[p['query_id']].positive_ids) for p in row['predictions']]
        values[(row['arm'], row['alpha'])] = {k: np.asarray([s[k] for s in scores]) for k in scores[0]}
        np.savez(folder / (name + '_per_query.npz'), **values[(row['arm'], row['alpha'])])
        save(folder / (name + '.json'), row)
        summaries.append({k: v for k, v in row.items() if k != 'predictions'})
    groups = read(args.output_dir / 'stage1/protocol.json')['val_groups']
    meta = read(args.output_dir / 'stage1/cache/val_metadata.json')
    by_id = dict(zip(meta['query_ids'], groups, strict=True))
    selected_groups = [by_id[q.query_id] for q in queries]
    comparisons = {}
    for alpha in cfg['replay_alphas']:
        comparisons[f'regularized_vs_native_alpha{alpha:g}'] = paired_comparison(
            [values[('native', alpha)]] * len(train_cfg['seeds']),
            [values[(f'regularized_seed{s}', alpha)] for s in train_cfg['seeds']],
            selected_groups, cfg['bootstrap_samples'], cfg['bootstrap_seed'])
    receipt = read(args.output_dir / 'input_receipt.json')['sha256']
    receipt.update({p.relative_to(args.output_dir).as_posix(): file_sha(p)
                    for p in args.output_dir.glob('shard*.json') if p.is_file()})
    receipt['shared_pair_scores.json'] = file_sha(args.output_dir / 'shared_pair_scores.json')
    save(args.output_dir / 'score_cache_receipt.json', {'sha256': receipt})
    result.update(results=summaries, comparisons=comparisons, query_count=len(queries),
        full_val=len(queries) == len(ds.queries), seeds=train_cfg['seeds'], model_mode=MODE,
        checkpoint_promoted=False, shared_job_audit=shards[0]['shared_job_audit'],
        gpu_shards=[s['profiling'] for s in shards],
        two_gpu_phase_wall_seconds_including_load_warmup_calibration=wall,
        limitations='CIRR val already seen; shared scores across seed-specific Top50 pools. '
                    'Seed averages are not a prediction ensemble. Group CIs do not prove private-test gains. '
                    'FP16 backbone/HF scorer, FP32 cached composition, normalized captions; no parity claim with RTX BF16. '
                    'No end-to-end serial online latency; indexing/cache/train separate. Ling.Sens. unmeasured.')
    save(args.output_dir / 'comparison.json', result)


def launch(args: Any, phase: str, shards: list[int]) -> None:
    def one(shard: int) -> None:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        log = args.output_dir / f'{phase}{shard}.log'
        command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--phase', phase,
                   '--data-dir', str(args.data_dir), '--output-dir', str(args.output_dir), '--shard', str(shard)]
        print(f'[phase] START {phase} GPU{shard}', flush=True)
        if run_streamed(command, log, ROOT, env):
            raise RuntimeError(f'{phase} GPU{shard} failed; keep partial ZIP')
        print(f'[phase] COMPLETE {phase} GPU{shard}', flush=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(one, shards))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['all', 'retrieve', 'score'], default='all')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/kaggle/residual_qwen_t4x2.yaml')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--reranker-path', type=Path)
    parser.add_argument('--query-limit', type=int)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--shard', type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    DatasetSplitGuard.assert_trainable('CIRR residual/Qwen experiment entry', args.data_dir)
    if args.phase == 'score':
        score_worker(args)
        return
    cfg = yaml.safe_load((args.config if args.phase == 'all' else args.output_dir / 'suite.yaml').read_text(encoding='utf-8'))
    tr_cfg = stage1.config(ROOT / cfg['training_config'])
    if args.phase == 'retrieve':
        retrieve(args, cfg, tr_cfg)
        return
    if args.query_limit is not None:
        cfg['query_limit'] = args.query_limit
    if (cfg['scope'] != 'cirr_regularized_residual_qwen_v1' or cfg['pool_size'] != 50
            or cfg['output_k'] != 50 or cfg['replay_alphas'] != [0.0, 0.68]
            or cfg['fusion_alpha'] != 0.68 or cfg['query_limit'] < 0):
        raise ValueError('Unexpected frozen residual/Qwen protocol')
    if args.reranker_path is None or args.reranker_path.name != cfg['reranker']['revision']:
        raise ValueError('Use a prepared pinned local Qwen snapshot')
    import torch
    if torch.cuda.device_count() < 2:
        raise RuntimeError('Two CUDA GPUs required; no fallback')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cfg['reranker_path'] = str(args.reranker_path.resolve())
    (args.output_dir / 'suite.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
    save(args.output_dir / 'comparison.json', {'complete': False, 'model_mode': MODE})
    sources = [p for d in ('src', 'pipeline_lab') for p in (ROOT / d).rglob('*.py')]
    sources += [Path(__file__).resolve(), ROOT / 'scripts/run_native_residual_ablation.py',
                ROOT / 'kaggle/shared/residual_qwen_runtime.py', ROOT / 'kaggle/shared/native_residual_runtime.py']
    sources += [ROOT / cfg['training_config'], ROOT / tr_cfg['audit_manifest']]
    provenance = {'source_sha256': {}, 'config_sha256': file_sha(args.output_dir / 'suite.yaml'),
                  'git_commit': None, 'git_status': 'Use source snapshot; Git metadata not recorded by notebook',
                  'hardware': SystemProfiler.get_hardware_info(),
                  'packages': {n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'numpy', 'Pillow', 'qwen-vl-utils')},
                  'reranker_snapshot': {p.name: file_sha(p) for p in sorted(args.reranker_path.iterdir()) if p.is_file()}}
    for source in sorted(set(sources)):
        relative = source.relative_to(ROOT).as_posix()
        target = args.output_dir / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        provenance['source_sha256'][relative] = file_sha(source)
    save(args.output_dir / 'provenance.json', provenance)
    tr_args = training_args(args, cfg)
    stage1.prepare(tr_args, tr_cfg)
    stage1.launch_workers(tr_args, 'cache', [('train', '0'), ('val', '1')])
    protocol = stage1.verify_protocol(tr_args.output_dir, tr_cfg, args.data_dir)
    protocol['cache_sha256'] = {p.relative_to(tr_args.output_dir).as_posix(): file_sha(p)
                               for p in (tr_args.output_dir / 'cache').iterdir() if p.is_file()}
    save(tr_args.output_dir / 'protocol.json', protocol)
    stage1.launch_workers(tr_args, 'train', [('residual_regularized', '0')])
    launch(args, 'retrieve', [0])
    names = ['suite.yaml', 'selection.json', 'retrieval.json', 'stage1/protocol.json', 'stage1/partition.json']
    names += [p.relative_to(args.output_dir).as_posix() for d in ('stage1/cache', 'stage1/residual_regularized')
              for p in (args.output_dir / d).iterdir() if p.is_file()]
    save(args.output_dir / 'input_receipt.json', {'sha256': {n: file_sha(args.output_dir / n) for n in names}})
    started = time.perf_counter()
    launch(args, 'score', [0, 1])
    summarize(args, cfg, tr_cfg, time.perf_counter() - started)
    print('[complete] Native and all three regularized seeds, alpha0/0.68; no promotion', flush=True)


if __name__ == '__main__':
    main()
