from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'kaggle'))
from benchmark_cirr_teacher import parse_judgment,summarize
from build_student_notebook import notebook
from src.data.group_holdout import file_sha,make_manifest
from src.data.schemas import CIRQuery,CorpusItem,RelevanceJudgment,PinPointTrainingViolationError
from src.data.student_ablation import candidate_pairs,training_partition
from src.training.student_ablation import accept_teacher,gallery_loss,paired_summary,positive_distribution,query_scores


class TestStudentAblation(unittest.TestCase):
    def test_partition_reserves_components_and_excludes_val_byte_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for iid in 'abcdefghi': (root/iid).write_bytes(iid.encode())
            (root/'metadata').write_text('{}')
            queries=[CIRQuery(group[0],[group[0]],[str(root/group[0])],'edit',group_members=list(group))
                     for group in ['abc','def','ghi']]
            train=SimpleNamespace(root_dir=root,corpus=[CorpusItem(i,str(root/i)) for i in 'abcdefghi'],
                queries=queries,qrels={q.query_id:RelevanceJudgment(q.query_id,{q.group_members[1]},{q.group_members[2]}) for q in queries})
            hashes={i:file_sha(root/i) for i in 'abcdefghi'}
            manifest=make_manifest(train,set(),hashes,{},1,42,{},[])
            manifest['metadata_sha256']={'metadata':file_sha(root/'metadata')}
            reserved=set(manifest['reserved_image_ids'])
            overlapping=next(i for i in 'adg' if i not in reserved)
            (root/'val_image').write_bytes(overlapping.encode())
            (root/'captions').mkdir();(root/'image_splits').mkdir()
            (root/'captions/cap.rc2.val.json').write_text('[]')
            (root/'image_splits/split.rc2.val.json').write_text('{}')
            val=SimpleNamespace(root_dir=root,corpus=[CorpusItem('val',str(root/'val_image'))])
            path=root/'audit.json';path.write_text(json.dumps(manifest))
            with patch.dict('os.environ',{'CS419_EVAL_REGISTRY':str(root/'registry.json')}):
                partition=training_partition(train,val,path,file_sha(path))
            self.assertEqual(len(partition['image_ids']),3)
            self.assertEqual(len(partition['query_ids']),1)
            self.assertFalse(set(partition['image_ids']) & reserved)
            self.assertNotIn(overlapping,partition['image_ids'])
            (root/'a').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'image inventory'):
                training_partition(train,val,path,file_sha(path))

    def test_candidates_reject_reserved_known_ambiguous_duplicate_and_alias(self) -> None:
        train=SimpleNamespace(queries=[CIRQuery('q',['a'],['a'],'edit',group_members=list('abc'))],
              corpus=[CorpusItem(i,i) for i in 'abcdef'],qrels={'q':RelevanceJudgment('q',{'b'},{'c'})})
        partition={'image_ids':list('abcde'),'query_ids':['q'],'image_sha256':{i:i for i in 'abcdef'},'soft_target_ids':{'q':['e']}}
        pair={'query_id':'q','candidate_id':'d'}
        self.assertEqual(candidate_pairs(train,partition,[pair])[0]['known_label'],'unjudged')
        for iid in 'abcef':
            with self.assertRaises(ValueError):candidate_pairs(train,partition,[{**pair,'candidate_id':iid}])
        with self.assertRaises(ValueError):candidate_pairs(train,partition,[pair,pair])
        partition['image_sha256']['d']='a'
        with self.assertRaises(ValueError):candidate_pairs(train,partition,[pair])

    def test_teacher_accepts_only_raw_consistent_positive_and_exact_inputs(self) -> None:
        pairs=[{'query_id':str(i),'candidate_id':'c','reference_ids':['r'],'instruction':'edit','known_label':'unjudged'} for i in range(4)]
        raw_positive=json.dumps({'label':'positive','checks':[{'condition':'red','status':'satisfied','evidence':'red visible'}]})
        raw_unknown=json.dumps({'label':'unknown','checks':[{'condition':'red','status':'uncertain','evidence':'occluded'}]})
        raw_negative=json.dumps({'label':'negative','checks':[{'condition':'red','status':'violated','evidence':'blue visible'}]})
        raws=[raw_positive,raw_unknown,raw_negative,'bad JSON']
        rows=[]
        for pair,raw in zip(pairs,raws):
            try: judgment=parse_judgment(raw);error=None
            except ValueError as e: judgment={'label':'unknown','checks':[]};error=f'{type(e).__name__}: {e}'
            rows.append({**pair,'raw':raw,'judgment':judgment,'schema_error':error})
        self.assertEqual(accept_teacher(rows,pairs,parse_judgment),{'0':['c']})
        self.assertNotIn('accuracy_all_including_abstentions',summarize(rows))
        with self.assertRaises(ValueError):accept_teacher(rows[:-1],pairs,parse_judgment)
        rows[0]['judgment']['label']='negative'
        with self.assertRaises(ValueError):accept_teacher(rows,pairs,parse_judgment)

    def test_soft_target_loss_matches_hand_calculation_and_has_finite_gradient(self) -> None:
        import torch
        queries=[{'query_id':'q','reference_ids':['r'],'positive_ids':['p']}]
        original=positive_distribution(queries,['p','extra','r'],{},.25,'cpu')
        augmented=positive_distribution(queries,['p','extra','r'],{'q':['extra']},.25,'cpu')
        self.assertTrue(torch.allclose(original,torch.tensor([[1.,0.,0.]])))
        self.assertTrue(torch.allclose(augmented,torch.tensor([[.8,.2,0.]])))
        q=torch.tensor([[1.,0.]],requires_grad=True)
        gallery=torch.tensor([[1.,0.],[0.,1.],[.7,.7]])
        loss=gallery_loss(q,gallery,augmented,torch.tensor([[False,False,True]]),1.)
        self.assertAlmostEqual(float(loss.detach()),math.log(math.e+1)-.8,places=6)
        loss.backward();self.assertTrue(bool(torch.isfinite(q.grad).all()))
        with self.assertRaises(ValueError):gallery_loss(q,gallery,augmented,torch.tensor([[True,False,False]]),1.)

    def test_paired_group_bootstrap_hand_known_gain_and_no_gain(self) -> None:
        b=query_scores(['bad','target'],{'target'})
        a=query_scores(['target','bad'],{'target'})
        baseline={k:np.asarray([v,v]) for k,v in b.items()}
        augmented={k:np.asarray([v,v]) for k,v in a.items()}
        result=paired_summary([baseline]*3,[augmented]*3,['same_group']*2,100,419)
        self.assertEqual(result['validation_groups'],1)
        self.assertGreater(result['group_bootstrap_95pct'][0],0)
        self.assertEqual(result['interpretation'],'consistent_positive_on_CIRR_val')
        same=paired_summary([baseline],[baseline],['a','b'],100,419)
        self.assertEqual(same['group_bootstrap_95pct'],[0.,0.])
        self.assertEqual(same['per_seed_deltas'],[0.])
        self.assertEqual(same['interpretation'],'no_consistent_improvement_demonstrated')

    def test_pinpoint_entrypoint_fails_before_loading_training_data(self) -> None:
        import run_student_ablation
        with patch.object(sys,'argv',['run_student_ablation','--phase','train','--data-dir','data/pinpoint','--output-dir','unused']), \
             self.assertRaises(PinPointTrainingViolationError):run_student_ablation.main()

    def test_notebook_cells_compile_and_never_attach_audit_outputs(self) -> None:
        value=notebook()
        for c in value['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
        source='\n'.join(''.join(c['source']) for c in value['cells'])
        self.assertIn("'--candidate-manifest'",source)
        self.assertNotIn('kaggle_results',source)
        self.assertIn('student-backbone',source)
        self.assertNotIn('ALLOW_DOWNLOADS=True',source)

    def test_backbone_local_path_keeps_strict_factory_without_fallback(self) -> None:
        from src.models.backbones import build_backbone
        with patch('src.models.backbones.BGEVLLargeBackbone') as loader:
            build_backbone({'backbone_name':'BAAI/BGE-VL-large','model_path':'/mount/model'},allow_fallback=False)
            self.assertEqual(loader.call_args.kwargs['model_name'],'/mount/model')


if __name__=='__main__':unittest.main()
