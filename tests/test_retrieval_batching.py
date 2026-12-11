"""Check mixed-query ordering and hardware-only batch selection."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pipeline_lab.batching import choose_probe
from pipeline_lab.run import rerank_mixed
from src.models.reranker import CrossModalReranker


class TestRetrievalBatching(unittest.TestCase):
    def test_choose_fastest_safe_batch_not_largest(self) -> None:
        probes = [dict(batch_size=16, oom=False, allocated_gib=8, free_gib=80, pairs_per_second=20),
                  dict(batch_size=32, oom=False, allocated_gib=16, free_gib=70, pairs_per_second=30),
                  dict(batch_size=64, oom=False, allocated_gib=24, free_gib=60, pairs_per_second=25),
                  dict(batch_size=128, oom=False, allocated_gib=90, free_gib=2, pairs_per_second=40)]
        self.assertEqual(choose_probe(probes, 86, 6), 32)
        with self.assertRaises(RuntimeError):
            choose_probe(probes, 1, 6)

    def test_single_query_path_delegates_identical_pairs(self) -> None:
        reranker = object.__new__(CrossModalReranker)
        values = np.array([0.1, 0.9], dtype=np.float32)
        with patch.object(reranker, 'score_pairs', return_value=values) as mock:
            actual = reranker._score_with_vlm(['r'], 'blue', ['a', 'b'])
        self.assertIs(actual, values)
        mock.assert_called_once_with([(['r'], 'blue', 'a'), (['r'], 'blue', 'b')])

    def test_mixed_chunks_reassemble_each_query_and_journal(self) -> None:
        queries = [SimpleNamespace(query_id='q1', reference_paths=['r1'], modification_text='blue'),
                   SimpleNamespace(query_id='q2', reference_paths=['r2'], modification_text='red')]
        rows = [{'query_id': 'q1', 'ids': ['a', 'b'], 'scores': [1, 0]},
                {'query_id': 'q2', 'ids': ['b', 'c'], 'scores': [1, 0]}]
        calls = []

        class FakeReranker:
            def score_pairs(self, pairs):
                calls.extend(pairs)
                return np.array([{'a': .1, 'b': .5, 'c': .9}[p[2]] for p in pairs], dtype=np.float32)

        def batches(items, size, score, failures):
            for i in range(0, len(items), size):
                chunk = items[i:i+size]
                yield chunk, score(chunk), .01

        with tempfile.TemporaryDirectory() as temporary, \
             patch('pipeline_lab.batching.calibrate', return_value={'selected_batch': 3}), \
             patch('pipeline_lab.batching.scored_batches', side_effect=batches), \
             patch('pipeline_lab.run.sync'), \
             patch('pipeline_lab.run.SystemProfiler') as profiler:
            profiler.return_value.end_session.return_value = {}
            preds, raw, profile = rerank_mixed(FakeReranker(), queries, rows,
                {'a': 'a', 'b': 'b', 'c': 'c'}, {'fusion_alpha': 1, 'reranker': {'batch_policy': {}}},
                Path(temporary), 'bge')
            self.assertEqual([p.query_id for p in preds], ['q1', 'q2'])
            self.assertEqual([p.ranked_image_ids for p in preds], [['b', 'a'], ['c', 'b']])
            self.assertEqual(calls, [(['r1'], 'blue', 'a'), (['r1'], 'blue', 'b'),
                                     (['r2'], 'red', 'b'), (['r2'], 'red', 'c')])
            self.assertEqual([len(r['probs']) for r in raw], [2, 2])
            journal = Path(temporary) / 'bge.rerank_progress.jsonl'
            self.assertEqual([json.loads(r)['query_id'] for r in journal.read_text().splitlines()], ['q1','q2'])
            self.assertEqual([b['pairs'] for b in profile['batches']], [3,1])
            self.assertEqual(profile['memory_progress_snapshots'][-1]['pairs'], '4/4')
            self.assertEqual(profile['memory_progress_snapshots'][-1]['image_occurrences'], '8/8')
