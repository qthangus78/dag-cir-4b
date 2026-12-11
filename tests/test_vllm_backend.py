"""Test experimental vLLM contracts without installing or running its CUDA engine."""
from __future__ import annotations

import ast
from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from scripts.benchmark_vllm_reranker import compare_scores, main
from src.data.schemas import CIRQuery, CorpusItem, RelevanceJudgment
from src.models.vllm_reranker import VLLMReranker, worker_parameter_count


class TestVLLMBackend(unittest.TestCase):
    def test_pilot_phase_reconstructs_metrics_and_comparison_without_gpu(self) -> None:
        cfg = yaml.safe_load(Path('configs/bge_qwen_vllm_pilot.yaml').read_text())
        cfg['vllm']['request_chunk_size'] = 3
        qs = [CIRQuery('q1',['r'],['r'],'blue'),CIRQuery('q2',['r'],['r'],'red')]
        ds = SimpleNamespace(queries=qs, corpus=[CorpusItem(x,x) for x in ['a','b','c','d']],
            qrels={'q1':RelevanceJudgment('q1',{'a'}),'q2':RelevanceJudgment('q2',{'d'})})
        rows = [{'query_id':'q1','ids':['a','b'],'scores':[1.,0.]},
                {'query_id':'q2','ids':['c','d'],'scores':[1.,0.]}]
        reference = {'query_ids':['q1','q2'],'model_mode':{'fallback_mode':False},
            'rerank_scores':[dict(rows[0],probs=[.8,.2]),dict(rows[1],probs=[.1,.9])],
            'predictions':[{'ranked_image_ids':['a','b']},{'ranked_image_ids':['d','c']}],
            'metrics':{'mAP@10':1.},'rerank_profiling':{'inference_wall_seconds':1.,
                'memory_footprint':{'peak_gpu_vram_mb':1024}}}
        engine = Mock(parameter_count=123)
        engine.score_pairs.side_effect = lambda pairs: np.array([{'a':.7,'b':.3,'c':.2,'d':.8}[p[2]] for p in pairs],dtype=np.float32)
        engine.memory.return_value = [{'peak_allocated_gib':2}]
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            (out/'suite.yaml').write_text(yaml.safe_dump(cfg))
            for name,value in [('selection.json',{'data_dir':'data/CIRR','dataset_sha256':'test','query_ids':['q1','q2']}),
                ('bge.result.json',reference),('bge.retrieval.json',{'rows':rows,'audit':{'total_parameters':20,'components':[]}})]:
                (out/name).write_text(json.dumps(value))
            with patch.object(sys,'argv',['benchmark','--work-dir',str(out)]), \
                 patch('scripts.benchmark_vllm_reranker.verify_source'), \
                 patch('scripts.benchmark_vllm_reranker.verify_dataset'), \
                 patch('scripts.benchmark_vllm_reranker.load_data',return_value=ds), \
                 patch('scripts.benchmark_vllm_reranker.resolve_snapshot',return_value='local'), \
                 patch('scripts.benchmark_vllm_reranker.VLLMReranker',return_value=engine), \
                 patch('scripts.benchmark_vllm_reranker.show_progress'), \
                 patch('scripts.benchmark_vllm_reranker.importlib.metadata.version',return_value='test'):
                main()
            result=json.loads((out/'vllm.result.json').read_text())
            self.assertEqual(result['metrics']['mAP@10'],1.)
            self.assertEqual(result['parameter_audit']['components'][0]['counted_mode'],'exact_pytorch')
            self.assertAlmostEqual(result['comparison']['score_mean_absolute_difference'],.1,places=6)
            self.assertIn('performance',result['comparison'])
            self.assertFalse(result['model_mode']['valid_for_submission'])

    def test_backend_score_comparison_refuses_other_candidates(self) -> None:
        a = [{'query_id': 'q', 'ids': ['a','b'], 'probs': [.1,.9]}]
        b = [{'query_id': 'q', 'ids': ['a','b'], 'probs': [.2,.8]}]
        self.assertAlmostEqual(compare_scores(a,b)['score_mean_absolute_difference'], .1)
        b[0]['ids'].reverse()
        with self.assertRaises(ValueError): compare_scores(a,b)

    def test_local_pooling_prompt_image_order_and_output_validation(self) -> None:
        processor = Mock()
        processor.apply_chat_template.return_value = 'rendered official prompt'
        engine = Mock()
        engine.apply_model.return_value = [123]
        engine.classify.return_value = [SimpleNamespace(outputs=SimpleNamespace(probs=[.7]))]
        llm = Mock(return_value=engine)
        with tempfile.TemporaryDirectory() as temporary:
            ref, candidate = Path(temporary)/'ref.png', Path(temporary)/'candidate.png'
            ref.write_bytes(b'fixture'); candidate.write_bytes(b'fixture')
            fake_utils = SimpleNamespace(fetch_image=Mock(side_effect=lambda item, image_patch_size: item['image']))
            with patch.dict(sys.modules, {'vllm': SimpleNamespace(LLM=llm, PoolingParams=Mock()),
                    'transformers': SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: processor)),
                    'qwen_vl_utils': fake_utils}), patch('src.models.vllm_reranker.importlib.metadata.version', return_value='0.23.0'):
                settings = yaml.safe_load(Path('configs/bge_qwen_vllm_pilot.yaml').read_text())
                model = VLLMReranker('local/model',settings['reranker'],settings['vllm'])
                values = model.score_pairs([([str(ref)],'blue',str(candidate))])
                self.assertAlmostEqual(float(values[0]),.7,places=6)
                self.assertAlmostEqual(float(model.score_candidates([str(ref)],'blue',[str(candidate)])[0]),.7,places=6)
                self.assertEqual(fake_utils.fetch_image.call_count,2)
                request = engine.classify.call_args.args[0][0]
                self.assertEqual(request['multi_modal_data']['image'],[str(ref),str(candidate)])
                self.assertEqual(llm.call_args.kwargs['runner'],'pooling')
                self.assertTrue(llm.call_args.kwargs['hf_overrides']['is_original_qwen3_reranker'])
                engine.classify.return_value = [SimpleNamespace(outputs=SimpleNamespace(probs=[.2,.8]))]
                with self.assertRaises(ValueError): model.score_pairs([([str(ref)],'blue',str(candidate))])
                engine.classify.return_value = [SimpleNamespace(outputs=SimpleNamespace(probs=[float('nan')]))]
                with self.assertRaises(ValueError): model.score_pairs([([str(ref)],'blue',str(candidate))])

    def test_worker_parameter_count_is_from_real_module_interface(self) -> None:
        model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(numel=lambda: 10),SimpleNamespace(numel=lambda: 20)]))
        self.assertEqual(worker_parameter_count(model),30)

    def test_notebook_is_pilot_not_automatic_fullval_and_compiles(self) -> None:
        sys.path.insert(0, str(Path('kaggle').resolve()))
        from build_vllm_notebook import notebook
        nb=notebook()
        sources=[]
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                source=''.join(cell['source']); compile(source, '<generated-vllm-cell>', 'exec'); sources.append(source)
        code='\n'.join(sources)
        self.assertIn('--retrieve-only',code)
        self.assertIn('benchmark_vllm_reranker.py',code)
        self.assertIn('install_vllm_environment',code)
        self.assertNotIn("'--queries','0'",code)
        cfg=yaml.safe_load(Path('configs/bge_qwen_vllm_pilot.yaml').read_text())
        self.assertEqual(cfg['query_limit'],32)
        self.assertLessEqual(cfg['vllm']['gpu_memory_utilization'],.9)
