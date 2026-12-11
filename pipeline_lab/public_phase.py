"""Public CSV inputs, label-free fusion and independently checked submission export."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any
import zipfile

import numpy as np

from src.data.schemas import QueryPrediction
from src.models.param_auditor import PipelineComplianceAuditor
from src.submission.codabench_exporter import export_codabench_submission, validate_predictions


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def csv_rows(content: bytes, header: list[str]) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(content.decode('utf-8-sig')), strict=True)
    if reader.fieldnames != header:
        raise ValueError('Public CSV header differs from the locked phase')
    rows = list(reader)
    if not rows or any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('Empty or malformed public CSV')
    return rows


def phase_tables(blob: bytes, expected_queries: int, expected_images: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    # Read two known members in memory; never extract train-data or arbitrary ZIP paths.
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        if len(archive.namelist()) != 2 or set(archive.namelist()) != {'queries.csv', 'images.csv'}:
            raise ValueError('Expected the exact public-inputs.zip members')
        queries = csv_rows(archive.read('queries.csv'), ['input_id', 'instruction', 'reference_image_id', 'reference_image_id_2'])
        images = csv_rows(archive.read('images.csv'), ['image_id', 'location'])
    qids, ids = [q['input_id'] for q in queries], [r['image_id'] for r in images]
    if (len(qids) != expected_queries or len(ids) != expected_images or len(set(qids)) != len(qids)
            or len(set(ids)) != len(ids) or any(not q.startswith('cirr:val:q:') for q in qids)
            or any(not i.startswith('cirr:img:') for i in ids)):
        raise ValueError('Wrong public phase IDs, duplicates or inventory')
    gallery = set(ids)
    for q in queries:
        refs = [q[k] for k in ('reference_image_id', 'reference_image_id_2') if q[k]]
        if not refs or not set(refs) <= gallery or not q['instruction'].strip():
            raise ValueError('Invalid public reference or instruction')
    return queries, images


def prepare_phase(public_zip: Path, cirr: Path, manifest: dict[str, Any], destination: Path,
                  expected_queries: int, expected_images: int) -> dict[str, Any]:
    from pipeline_lab.progress import show_progress
    import time
    queries, images = phase_tables(public_zip.read_bytes(), expected_queries, expected_images)
    corpus = []
    started = time.perf_counter()
    for i, row in enumerate(images, 1):
        path = (cirr / row['location']).resolve()
        path.relative_to(cirr.resolve())
        relative = path.relative_to(cirr.resolve()).as_posix()
        receipt = manifest['files']['CIRR/' + relative]
        if path.stat().st_size != receipt['bytes'] or sha(path.read_bytes()) != receipt['sha256']:
            raise ValueError(f'Public gallery image checksum mismatch: {row["image_id"]}')
        corpus.append({'image_id': row['image_id'], 'image_path': str(path)})
        if i % 250 == 0 or i == len(images):
            show_progress('public-input', i, len(images), started, 'unique_images', include_cuda=False)
    converted = [{'query_id': q['input_id'], 'modification_text': q['instruction'],
                  'positive_ids': [], 'hard_negative_ids': [],
                  'reference_ids': [q[k] for k in ('reference_image_id', 'reference_image_id_2') if q[k]]} for q in queries]
    destination.mkdir(parents=True, exist_ok=False)
    for name, value in [('corpus.json', corpus), ('queries.json', converted)]:
        (destination / name).write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    with zipfile.ZipFile(public_zip) as z:
        for name in ('queries.csv', 'images.csv'):
            (destination / name).write_bytes(z.read(name))
    return {'query_ids': [q['input_id'] for q in queries], 'gallery_ids': [r['image_id'] for r in images],
            'local_eval_metadata': {name: manifest['files']['CIRR/' + name]
                                    for name in ('captions/cap.rc2.val.json', 'image_splits/split.rc2.val.json')
                                    if 'CIRR/' + name in manifest['files']},
            'references': {q['input_id']: [q[k] for k in ('reference_image_id', 'reference_image_id_2') if q[k]] for q in queries},
            'public_inputs_sha256': sha(public_zip.read_bytes()), 'public_labels_used_for_ranking': False,
            'phase': 'Training - Public Test', 'csv_sha256': {name: sha((destination / name).read_bytes()) for name in ('queries.csv', 'images.csv')}}


def fuse(rows: list[dict[str, Any]], scored: list[dict[str, Any]], alpha: float, k: int) -> list[QueryPrediction]:
    if not 0 <= alpha <= 1 or not 1 <= k <= 50:
        raise ValueError('Invalid fusion/output depth')
    raw = {r['query_id']: r for r in scored}
    if len(raw) != len(scored) or [r['query_id'] for r in rows] != [r['query_id'] for r in scored]:
        raise ValueError('Query mapping differs')
    predictions = []
    for row in rows:
        cache = raw[row['query_id']]
        p = np.asarray(cache['probs'], dtype=np.float32)
        if (len(set(cache['ids'])) != len(cache['ids']) or p.shape != (len(cache['ids']),)
                or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()):
            raise ValueError('Invalid raw HF scores')
        lookup = dict(zip(cache['ids'], p, strict=True))
        prior = np.asarray(row['scores'], dtype=np.float32)
        if (len(set(row['ids'])) != len(row['ids']) or prior.shape != (len(row['ids']),)
                or len(prior) < k or not np.isfinite(prior).all() or not set(row['ids']) <= set(lookup)):
            raise ValueError('Incomplete or invalid candidate prior')
        prior = (prior - prior.min()) / max(float(np.ptp(prior)), 1e-8)
        values = (1 - alpha) * prior + alpha * np.asarray([lookup[i] for i in row['ids']], dtype=np.float32)
        order = np.argsort(-values, kind='stable')[:k]
        predictions.append(QueryPrediction(row['query_id'], [row['ids'][int(i)] for i in order]))
    return predictions


def validate_origin(origin: dict[str, Any], run_mode: str) -> None:
    """An uncommitted snapshot can be measured, but cannot become a submission."""
    if run_mode not in {'experiment', 'submission'}:
        raise ValueError('Unknown public inference run mode')
    if run_mode == 'submission' and (not origin.get('git_commit') or origin.get('git_dirty') is not False):
        raise ValueError('Submission requires reviewed source from a clean commit')


def checked_experiment(predictions: list[QueryPrediction], phase: dict[str, Any], audit: dict[str, Any],
                       origin: dict[str, Any], out: Path) -> dict[str, Any]:
    """Save auditable inference results only; never create a submission ZIP."""
    if not audit.get('compliant') or not audit.get('components') or any(
            c['counted_mode'] != 'exact_pytorch' for c in audit['components']):
        raise ValueError('Real exact parameter audit required; fallback experiments are forbidden')
    auditor = PipelineComplianceAuditor()
    for component in audit['components']:
        auditor.add_audited_component(component)
    validate_predictions(predictions, phase['query_ids'], min_k=50, max_k=50)
    by_id = {p.query_id: p for p in predictions}
    ordered = [by_id[q] for q in phase['query_ids']]
    gallery = set(phase['gallery_ids'])
    for p in ordered:
        if not set(p.ranked_image_ids) <= gallery or set(p.ranked_image_ids) & set(phase['references'][p.query_id]):
            raise ValueError('Experiment prediction contains a non-public ID or reference')
    if out.exists():
        raise FileExistsError('Preserve previous public experiment results')
    paths = export_codabench_submission(ordered, out, expected_query_ids=phase['query_ids'], create_zip=False)
    mode = {'fallback_mode': False, 'valid_for_submission': False,
            'reason': 'Inference-only experiment; source may be uncommitted; no submission ZIP'}
    diagnostics = {'model_mode': mode, 'compliance_audit': auditor.to_dict(), 'run_config': origin,
                   'phase': phase, 'codabench_score': None, 'run_mode': 'experiment',
                   'prediction_sha256': sha(Path(paths['json']).read_bytes())}
    (out / 'pipeline_diagnostics.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
    return {'paths': paths, 'model_mode': mode,
            'validation': {'queries': len(ordered), 'parameters': auditor.total_parameters, 'passed': True}}


def checked_export(predictions: list[QueryPrediction], phase: dict[str, Any], audit: dict[str, Any],
                   origin: dict[str, Any], out: Path) -> dict[str, Any]:
    if not origin.get('git_commit') or origin.get('git_dirty') is not False:
        raise ValueError('Submission requires an embedded source snapshot from a clean commit')
    if not audit.get('compliant') or not audit.get('components') or any(c['counted_mode'] != 'exact_pytorch' for c in audit['components']):
        raise ValueError('Real exact parameter audit required; no fallback submission')
    auditor = PipelineComplianceAuditor()
    for component in audit['components']:
        auditor.add_audited_component(component)
    validate_predictions(predictions, phase['query_ids'], min_k=50, max_k=50)
    by_id = {p.query_id: p for p in predictions}
    ordered = [by_id[q] for q in phase['query_ids']]
    gallery = set(phase['gallery_ids'])
    for p in ordered:
        if not set(p.ranked_image_ids) <= gallery or set(p.ranked_image_ids) & set(phase['references'][p.query_id]):
            raise ValueError('Prediction contains a non-public ID or reference image')
    if out.exists():
        raise FileExistsError('Preserve previous public submissions')
    paths = export_codabench_submission(ordered, out, expected_query_ids=phase['query_ids'])
    with zipfile.ZipFile(paths['zip']) as z:
        if z.namelist() != ['submission.csv']:
            raise ValueError('Submission ZIP must contain only submission.csv')
        saved = list(csv.DictReader(io.StringIO(z.read('submission.csv').decode('utf-8'))))
        if [r['input_id'] for r in saved] != phase['query_ids'] or any(
            json.loads(r['image_ids']) != p.ranked_image_ids for r, p in zip(saved, ordered, strict=True)):
            raise ValueError('Round-trip CSV verification failed')
    diagnostics = {'model_mode': {'fallback_mode': False, 'valid_for_submission': True},
                   'compliance_audit': auditor.to_dict(), 'run_config': origin,
                   'phase': phase, 'codabench_score': None,
                   'zip_sha256': sha(Path(paths['zip']).read_bytes())}
    (out / 'pipeline_diagnostics.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
    from scripts.check_retrieval_export import check_export
    query_count, parameters = check_export(Path(paths['zip']), diagnostics, phase['query_ids'], phase['gallery_ids'])
    return {'paths': paths, 'zip_sha256': diagnostics['zip_sha256'], 'model_mode': diagnostics['model_mode'],
            'preflight': {'queries': query_count, 'parameters': parameters, 'passed': True}}
