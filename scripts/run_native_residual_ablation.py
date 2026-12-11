"""Paired native-preserving DAG experiment, with isolated T4 feature/train workers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'kaggle')]

import numpy as np
import yaml

from src.data.cirr_dataset import CIRRDataset
from src.data.group_holdout import components, file_sha
from src.data.query_normalizer import QueryNormalizer
from src.data.schemas import DatasetSplitGuard, RelevanceJudgment
from src.data.student_ablation import json_sha, training_partition
from src.models.backbones import build_backbone
from src.models.native_residual_dag import build_native_residual_dag, estimate_native_residual_params
from src.models.param_auditor import PipelineComplianceAuditor
from src.training.native_residual import compose, evaluate, feature_tensors, objective, paired_comparison, training_targets
from pipeline_lab.progress import run_streamed, show_progress


MODE = {'fallback_mode': False, 'valid_for_submission': False,
        'reason': 'experimental native-residual stage1; no reranker or submission; no checkpoint promotion'}


def save(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    if cfg['scope'] != 'cirr_native_residual_dag_v1' or cfg['primary_metric'] != 'Overall_Score':
        raise ValueError('Unexpected residual experiment protocol')
    for key in ('epochs', 'batch_size', 'eval_batch_size', 'encode_batch_size', 'bootstrap_samples', 'progress_interval_steps'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'Invalid {key}')
    if (cfg['arms'].keys() != {'residual', 'residual_regularized'} or cfg['arms']['residual'] != 0
            or cfg['arms']['residual_regularized'] <= 0):
        raise ValueError('Expected unregularized and regularized residual arms')
    if not cfg['seeds'] or len(set(cfg['seeds'])) != len(cfg['seeds']):
        raise ValueError('Need unique paired seeds')
    if cfg['temperature'] <= 0 or cfg['head']['residual_scale'] <= 0 or cfg['initial_identity_atol'] < 0:
        raise ValueError('Invalid residual scale, temperature or identity tolerance')
    expected = estimate_native_residual_params(cfg['backbone']['embed_dim'], cfg['head']['hidden_dim'])
    if expected != cfg['head']['expected_params']:
        raise ValueError('Head parameter declaration differs from architecture')
    return cfg


def verify_protocol(out: Path, cfg: dict[str, Any], data_dir: Path) -> dict[str, Any]:
    DatasetSplitGuard.assert_trainable('CIRR residual training entry', data_dir)
    protocol = read(out / 'protocol.json')
    if protocol['config'] != cfg or Path(protocol['data_dir']).resolve() != data_dir.resolve():
        raise ValueError('Frozen config/data path changed')
    for name, sha in protocol['source_sha256'].items():
        if file_sha(ROOT / name) != sha or file_sha(out / 'source_snapshot' / name) != sha:
            raise ValueError(f'Source changed: {name}')
    if file_sha(out / 'partition.json') != protocol['partition_file_sha256']:
        raise ValueError('Reserved partition changed')
    for relative, sha in protocol.get('cache_sha256', {}).items():
        if file_sha(out / relative) != sha:
            raise ValueError('Feature cache changed after freeze')
    return protocol


def prepare(args: Any, cfg: dict[str, Any]) -> None:
    """Guard and freeze all inputs before any model is loaded."""
    from pipeline_lab.run import dataset_hash
    train = CIRRDataset(args.data_dir, split='train', for_training=True)
    val = CIRRDataset(args.data_dir, split='val', for_training=False)
    for split, ds in (('train', train), ('val', val)):
        if (len(ds.corpus) != cfg[f'expected_{split}_images']
                or len(ds.queries) != cfg[f'expected_{split}_queries']):
            raise ValueError(f'Wrong CIRR {split} inventory')
    if dataset_hash(val) != cfg['expected_val_sha256']:
        raise ValueError('Val content differs from the original full-val baseline')
    partition = training_partition(train, val, ROOT / cfg['audit_manifest'], cfg['audit_manifest_sha256'])
    if (args.model_path is None or args.model_path.name != cfg['backbone']['revision']
            or not (args.model_path / 'model.safetensors').is_file()):
        raise ValueError('Use the prepared local BGE snapshot; no model downloads in training')
    annotations = json.loads((val.root_dir / 'captions/cap.rc2.val.json').read_text(encoding='utf-8'))
    graph = components(val, partition['val_image_sha256'],
                       {str(row['pairid']): sorted(row.get('target_soft', {})) for row in annotations})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    out = args.output_dir
    (out / 'cache').mkdir()
    save(out / 'partition.json', partition)
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
    sources = [p for directory in ('src', 'pipeline_lab') for p in (ROOT / directory).rglob('*.py')]
    sources += [Path(__file__).resolve(), ROOT / 'kaggle/shared/native_residual_runtime.py',
                ROOT / 'kaggle/teacher_notebook_runtime.py', ROOT / 'kaggle/process_monitor.py']
    protocol = {'config': cfg, 'data_dir': str(args.data_dir.resolve()), 'model_mode': MODE,
                'partition_file_sha256': file_sha(out / 'partition.json'),
                'val_groups': [graph[q.reference_ids[0]] for q in val.queries],
                'source_sha256': {}, 'backbone_snapshot': {},
                'training_images': len(partition['image_ids']), 'training_queries': len(partition['query_ids']),
                'reserved_images': partition['reserved_images'], 'reserved_queries': partition['reserved_queries'],
                'val_overlap_components_excluded': partition['val_overlap_components_excluded'],
                'normalizer': 'QueryNormalizer.canonical_text, same as historical student protocol',
                'selection': 'fixed final epoch for every paired seed; no best-epoch/seed selection',
                'backbone_revision': cfg['backbone']['revision']}
    for source in sorted(set(sources)):
        relative = source.relative_to(ROOT).as_posix()
        protocol['source_sha256'][relative] = file_sha(source)
        target = out / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    print('[snapshot] Hashing the local pinned BGE snapshot before feature workers', flush=True)
    for path in sorted(args.model_path.iterdir()):
        if path.is_file():
            protocol['backbone_snapshot'][path.name] = file_sha(path)
    save(out / 'protocol.json', protocol)
    print(f'[partition] train={len(partition["query_ids"])}, images={len(partition["image_ids"])}; '
          f'reserved={partition["reserved_queries"]}; val-overlap components={len(partition["val_overlap_components_excluded"])}', flush=True)


def cache_worker(args: Any, cfg: dict[str, Any]) -> None:
    import torch
    protocol = verify_protocol(args.output_dir, cfg, args.data_dir)
    split = args.split
    ds = CIRRDataset(args.data_dir, split=split, for_training=split == 'train')
    partition = read(args.output_dir / 'partition.json')
    paths = {c.image_id: c.image_path for c in ds.corpus}
    ids = partition['image_ids'] if split == 'train' else [c.image_id for c in ds.corpus]
    wanted = set(partition['query_ids']) if split == 'train' else None
    queries = [q for q in ds.queries if wanted is None or q.query_id in wanted]
    expected_hashes = partition['image_sha256'] if split == 'train' else partition['val_image_sha256']
    for iid in ids:
        if file_sha(Path(paths[iid])) != expected_hashes[iid]:
            raise ValueError('Image changed after partition freeze')
    metadata_hashes = (read(ROOT / cfg['audit_manifest'])['metadata_sha256'] if split == 'train'
                       else partition['val_metadata_sha256'])
    for name, sha in metadata_hashes.items():
        if file_sha(args.data_dir / name) != sha:
            raise ValueError('Metadata changed after partition freeze')
    if split == 'train':
        DatasetSplitGuard.assert_no_eval_overlap('CIRR cached training images', ids)
    for name, sha in protocol['backbone_snapshot'].items():
        if file_sha(args.model_path / name) != sha:
            raise ValueError('BGE snapshot changed after freeze')
    backbone = build_backbone({**cfg['backbone'], 'model_path': str(args.model_path)}, allow_fallback=False)
    if backbone.is_fallback:
        raise ValueError('Fallback cache forbidden')
    audit = PipelineComplianceAuditor()
    entry = audit.register_component('backbone', cfg['backbone']['backbone_name'], 'MIT',
        cfg['backbone']['expected_params'], backbone.torch_module, cfg['backbone']['dtype'])
    if entry.param_count != cfg['backbone']['expected_params']:
        raise ValueError('Unexpected BGE parameter count')
    print(f'[preflight] START {split}: image + text forward', flush=True)
    backbone.encode_images_raw([paths[ids[0]]], 1)
    backbone.encode_texts_raw([queries[0].modification_text], 1)
    print(f'[preflight] PASS {split}; encoding features', flush=True)
    normalizer = QueryNormalizer()
    normalized = [normalizer.normalize(q.modification_text) for q in queries]
    batch = cfg['encode_batch_size']
    started = time.perf_counter()
    raw_images = backbone.encode_images_raw([paths[iid] for iid in ids], batch,
        progress_callback=lambda done, total: show_progress(f'encode-{split}', done, total, started, 'unique_gallery_images'))
    image_seconds = time.perf_counter() - started
    text_started = time.perf_counter()
    texts = []
    for start in range(0, len(queries), batch):
        texts.append(backbone.encode_texts_raw([q.canonical_text for q in normalized[start:start + batch]], batch))
        show_progress(f'text-{split}', min(start + batch, len(queries)), len(queries), text_started, 'queries')
    text_seconds = time.perf_counter() - text_started
    from src.models.dag_cir_head import effective_ortho_beta
    arrays = {'images': raw_images, 'texts': np.concatenate(texts).astype(np.float32),
              'beta': np.asarray([effective_ortho_beta(cfg['ortho_repulsion_beta'], q.is_swap_or_remove, q.has_negation)
                                  for q in normalized], dtype=np.float32)}
    if any(not np.isfinite(value).all() for value in arrays.values()) or (np.linalg.norm(raw_images, axis=1) == 0).any():
        raise ValueError('Invalid backbone features')
    metadata = {'split': split, 'image_ids': ids, 'query_ids': [q.query_id for q in queries],
                'queries': [{'query_id': q.query_id, 'reference_ids': q.reference_ids,
                             'positive_ids': sorted(ds.qrels[q.query_id].positive_ids),
                             'hard_negative_ids': sorted(ds.qrels[q.query_id].hard_negative_ids)} for q in queries]}
    folder = args.output_dir / 'cache'
    feature_file = folder / f'{split}_features.npz'
    metadata_file = folder / f'{split}_metadata.json'
    np.savez(feature_file, **arrays)
    save(metadata_file, metadata)
    save(folder / f'{split}_report.json', {'audit': audit.to_dict(), 'model_mode': MODE,
         'feature_sha256': file_sha(feature_file), 'metadata_sha256': file_sha(metadata_file),
         'image_encode_seconds': image_seconds, 'text_encode_seconds': text_seconds,
         'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
         'split_role': 'training' if split == 'train' else 'evaluation_only'})


def load_cache(out: Path, split: str, device: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    folder = out / 'cache'
    report = read(folder / f'{split}_report.json')
    if (file_sha(folder / f'{split}_features.npz') != report['feature_sha256']
            or file_sha(folder / f'{split}_metadata.json') != report['metadata_sha256']
            or report['model_mode']['fallback_mode']):
        raise ValueError('Changed or fallback feature cache')
    metadata = read(folder / f'{split}_metadata.json')
    if metadata['split'] != split:
        raise ValueError('Feature cache split mismatch')
    if split == 'train':
        DatasetSplitGuard.assert_no_eval_overlap('CIRR residual train cache', metadata['image_ids'])
    with np.load(folder / f'{split}_features.npz', allow_pickle=False) as arrays:
        features = feature_tensors(dict(arrays), metadata, device)
    return features, metadata, report


def state_sha(state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def identity_check(head: Any, features: dict[str, Any], batch_size: int, tolerance: float) -> dict[str, Any]:
    import torch
    head.eval()
    maximum = 0.0
    with torch.inference_mode():
        for start in range(0, len(features['refs']), batch_size):
            idx = torch.arange(start, min(start + batch_size, len(features['refs'])), device=features['refs'].device)
            output, native = compose(head, features, idx)
            if not torch.isfinite(output).all() or not torch.isfinite(native).all():
                raise ValueError('Nonfinite initial head/native vectors')
            maximum = max(maximum, float((output - native).abs().max()))
    if not np.isfinite(maximum) or maximum > tolerance:
        raise ValueError('Initial residual head does not preserve native features')
    return {'maximum_absolute_error': maximum, 'tolerance': tolerance, 'passed': True}


def train_worker(args: Any, cfg: dict[str, Any]) -> None:
    import torch
    protocol = verify_protocol(args.output_dir, cfg, args.data_dir)
    partition = read(args.output_dir / 'partition.json')
    tr, tm, cache_report = load_cache(args.output_dir, 'train', 'cuda')
    va, vm, _ = load_cache(args.output_dir, 'val', 'cuda')
    targets, excluded = training_targets(tm, partition, 'cuda')
    qrels = {q['query_id']: RelevanceJudgment(q['query_id'], set(q['positive_ids']), set(q['hard_negative_ids']))
             for q in vm['queries']}
    arm = args.arm
    folder = args.output_dir / arm
    folder.mkdir(exist_ok=False)
    baseline = evaluate(None, va, vm, qrels, cfg['eval_batch_size'], f'{arm}-native-val')
    save(folder / 'native.json', {k: v for k, v in baseline.items() if k != 'per_query'})
    np.savez(folder / 'native_per_query.npz', **baseline['per_query'])
    n = len(tm['queries'])
    steps = (n + cfg['batch_size'] - 1) // cfg['batch_size']
    for seed in cfg['seeds']:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True)
        head = build_native_residual_dag(cfg['backbone']['embed_dim'], cfg['head']['hidden_dim'],
                                        cfg['head']['dropout'], cfg['head']['residual_scale']).cuda()
        initial_sha = state_sha(head.state_dict())
        checks = {split: identity_check(head, f, cfg['eval_batch_size'], cfg['initial_identity_atol'])
                  for split, f in (('train', tr), ('val', va))}
        print(f'[identity] {arm} seed={seed}: {checks}', flush=True)
        audit = PipelineComplianceAuditor()
        for entry in cache_report['audit']['components']:
            audit.add_audited_component(entry)
        entry = audit.register_component('native_residual_dag', 'Native-Residual-DAG-v1', 'MIT',
                                         cfg['head']['expected_params'], head, 'float32')
        if entry.param_count != cfg['head']['expected_params']:
            raise ValueError('Unexpected residual-head parameter count')
        optimizer = torch.optim.AdamW(head.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps * cfg['epochs'])
        generator = torch.Generator().manual_seed(seed)
        history = []
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for epoch in range(1, cfg['epochs'] + 1):
            head.train()
            permutation = torch.randperm(n, generator=generator).to('cuda')
            total_loss = total_retrieval = total_drift = 0.0
            seen = 0
            for step, start in enumerate(range(0, n, cfg['batch_size']), 1):
                indices = permutation[start:start + cfg['batch_size']]
                output, native = compose(head, tr, indices)
                loss, retrieval, drift = objective(output, native, tr['images'], targets[indices], excluded[indices],
                                                    cfg['temperature'], cfg['arms'][arm])
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training objective; no fallback or silent restart')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(head.parameters(), cfg['gradient_clip_norm'], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                seen += len(indices)
                total_loss += float(loss.detach()) * len(indices)
                total_retrieval += float(retrieval.detach()) * len(indices)
                total_drift += float(drift.detach()) * len(indices)
                if step % cfg['progress_interval_steps'] == 0 or step == steps:
                    show_progress(f'train-{arm}', (epoch - 1) * steps + step, cfg['epochs'] * steps,
                        started, 'optimizer_steps', seed=seed, epoch=f'{epoch}/{cfg["epochs"]}',
                        batch_size=len(indices), loss=round(float(loss.detach()), 6),
                        native_drift=round(float(drift.detach()), 6), grad_norm=round(float(norm), 6))
            history.append({'epoch': epoch, 'loss': total_loss / seen, 'retrieval_loss': total_retrieval / seen,
                            'native_drift': total_drift / seen, 'optimizer_steps': epoch * steps})
            save(folder / f'seed{seed}_history.json', history)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - started
        train_peak = torch.cuda.max_memory_allocated() / 2**30
        del optimizer, scheduler
        final = evaluate(head, va, vm, qrels, cfg['eval_batch_size'], f'{arm}-seed{seed}-val')
        np.savez(folder / f'seed{seed}_per_query.npz', **final.pop('per_query'))
        report = {**final, 'arm': arm, 'seed': seed, 'identity_checks': checks,
                  'initial_state_sha256': initial_sha, 'final_state_sha256': state_sha(head.state_dict()),
                  'parameter_audit': audit.to_dict(), 'model_mode': MODE, 'history': history,
                  'optimizer_steps': steps * cfg['epochs'], 'selection': 'fixed_final_epoch',
                  'training_seconds': train_seconds, 'training_peak_allocated_gib': train_peak,
                  'training_memory_scope': 'cached FP32 features + head + optimizer; frozen BGE is unloaded',
                  'cache_fingerprints': {split: read(args.output_dir / f'cache/{split}_report.json')['feature_sha256']
                                         for split in ('train', 'val')}}
        save(folder / f'seed{seed}.json', report)
        torch.save({'format': 'native_residual_dag_v1_experiment_only', 'model_state_dict': head.state_dict(),
                    'config': cfg, 'backbone_model': cfg['backbone']['backbone_name'], 'epoch': cfg['epochs'],
                    'arm': arm, 'seed': seed, 'protocol_sha256': file_sha(args.output_dir / 'protocol.json'),
                    'model_mode': MODE}, folder / f'seed{seed}_head.pt')
        del head
        torch.cuda.empty_cache()


def summarize(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    protocol = read(out / 'protocol.json')
    groups = protocol['val_groups']
    arms = list(cfg['arms'])
    scores: dict[str, list[dict[str, np.ndarray]]] = {}
    reports: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        reports[arm] = [read(out / arm / f'seed{seed}.json') for seed in cfg['seeds']]
        scores[arm] = []
        for seed, report in zip(cfg['seeds'], reports[arm]):
            expected_steps = ((protocol['training_queries'] + cfg['batch_size'] - 1) // cfg['batch_size']) * cfg['epochs']
            if (report['seed'] != seed or report['arm'] != arm or report['selection'] != 'fixed_final_epoch'
                    or report['optimizer_steps'] != expected_steps or report['model_mode'] != MODE
                    or report['parameter_audit']['total_parameters'] > 4_000_000_000
                    or not report['parameter_audit']['compliant']
                    or any(c['counted_mode'] != 'exact_pytorch' for c in report['parameter_audit']['components'])
                    or not all(c['passed'] for c in report['identity_checks'].values())
                    or len(report['predictions']) != len(groups)):
                raise ValueError('Invalid completed training report')
            with np.load(out / arm / f'seed{seed}_per_query.npz', allow_pickle=False) as archive:
                values = dict(archive)
            if any(value.shape != (len(groups),) or not np.isfinite(value).all() for value in values.values()):
                raise ValueError('Incomplete/nonfinite per-query validation scores')
            scores[arm].append(values)
    for left, right in zip(reports[arms[0]], reports[arms[1]]):
        if (left['initial_state_sha256'] != right['initial_state_sha256']
                or left['optimizer_steps'] != right['optimizer_steps']
                or left['cache_fingerprints'] != right['cache_fingerprints']):
            raise ValueError('Arms did not share initialization, cache and training steps')
    with np.load(out / arms[0] / 'native_per_query.npz', allow_pickle=False) as archive:
        native = dict(archive)
    with np.load(out / arms[1] / 'native_per_query.npz', allow_pickle=False) as archive:
        if any(not np.array_equal(native[key], archive[key]) for key in native):
            raise ValueError('Native baseline differs between GPUs; review before comparing')
    comparisons = {arm + '_vs_native': paired_comparison([native] * len(cfg['seeds']), scores[arm], groups,
                    cfg['bootstrap_samples'], cfg['bootstrap_seed']) for arm in arms}
    comparisons['regularized_vs_residual'] = paired_comparison(scores[arms[0]], scores[arms[1]], groups,
                    cfg['bootstrap_samples'], cfg['bootstrap_seed'])
    return {'complete': True, 'model_mode': MODE, 'native_metrics': read(out / arms[0] / 'native.json')['metrics'],
            'comparisons': comparisons, 'seeds': cfg['seeds'], 'scope': cfg['scope'],
            'training_queries': protocol['training_queries'], 'training_images': protocol['training_images'],
            'val_queries': len(groups), 'checkpoint_promoted': False,
            'limitations': 'Stage1 only, FP16 frozen BGE, normalized captions; CIRR val already seen. '
                           'No comparison against ensemble reranker scores, no PinPoint claim. '
                           'No paraphrase set, Ling.Sens. unmeasured. No end-to-end serial online latency.'}


def launch_workers(args: Any, phase: str, entries: list[tuple[str, str]]) -> None:
    def launch(item: tuple[str, str]) -> None:
        name, device = item
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, CUBLAS_WORKSPACE_CONFIG=':4096:8',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
        command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--phase', phase,
                   '--config', str(args.config), '--data-dir', str(args.data_dir), '--output-dir', str(args.output_dir)]
        command += ['--split' if phase == 'cache' else '--arm', name]
        if phase == 'cache':
            command += ['--model-path', str(args.model_path)]
        print(f'[phase] START {phase}={name} physical_GPU={device}', flush=True)
        log = args.output_dir / 'logs' / f'{phase}_{name}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        # Inherit the outer notebook monitor's process group for complete cancellation.
        if run_streamed(command, log, ROOT, env) != 0:
            raise RuntimeError(f'{phase} worker failed: {name}; see {log}')
        print(f'[phase] COMPLETE {phase}={name}', flush=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(launch, entries))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['all', 'cache', 'train'], default='all')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/kaggle/native_residual_t4x2.yaml')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'val'])
    parser.add_argument('--arm', choices=['residual', 'residual_regularized'])
    args = parser.parse_args()
    DatasetSplitGuard.assert_trainable('CIRR native residual entry', args.data_dir)
    cfg = config(args.config)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Real CUDA required; no CPU/fallback experiment')
    if args.phase == 'all':
        if torch.cuda.device_count() < 2:
            raise RuntimeError('Two distinct CUDA devices are required for this notebook')
        prepare(args, cfg)
        save(args.output_dir / 'status.json', {'complete': False, 'phase': 'cache', 'model_mode': MODE})
        launch_workers(args, 'cache', [('train', '0'), ('val', '1')])
        protocol = verify_protocol(args.output_dir, cfg, args.data_dir)
        protocol['cache_sha256'] = {p.relative_to(args.output_dir).as_posix(): file_sha(p)
                                   for p in (args.output_dir / 'cache').iterdir() if p.is_file()}
        save(args.output_dir / 'protocol.json', protocol)
        save(args.output_dir / 'status.json', {'complete': False, 'phase': 'train', 'model_mode': MODE})
        launch_workers(args, 'train', [('residual', '0'), ('residual_regularized', '1')])
        verify_protocol(args.output_dir, cfg, args.data_dir)
        result = summarize(args.output_dir, cfg)
        save(args.output_dir / 'comparison.json', result)
        save(args.output_dir / 'status.json', {'complete': True, 'phase': 'finished', 'model_mode': MODE})
        print(json.dumps(result, indent=2), flush=True)
    elif args.phase == 'cache':
        if args.split is None or args.model_path is None:
            parser.error('Cache worker requires --split and --model-path')
        cache_worker(args, cfg)
    else:
        if args.arm is None:
            parser.error('Training worker requires --arm')
        train_worker(args, cfg)


if __name__ == '__main__':
    main()
