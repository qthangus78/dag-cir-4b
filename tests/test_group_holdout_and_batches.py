from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from teacher_batching import adaptive_batches, completion_length
from src.data.group_holdout import components, file_sha, load_selection, make_manifest
from src.data.schemas import CIRQuery, CorpusItem, RelevanceJudgment


class TestIndependentAudit(unittest.TestCase):
    def test_targets_outside_group_and_duplicate_bytes_connect_components(self) -> None:
        queries = [CIRQuery("q1", ["a"], ["a"], "change", group_members=["a","b"]),
                   CIRQuery("q2", ["d"], ["d"], "change", group_members=["d","e"])]
        data = SimpleNamespace(corpus=[CorpusItem(i,i) for i in "abcdef"], queries=queries,
                               qrels={"q1":RelevanceJudgment("q1",{"c"},{"b"}),
                                      "q2":RelevanceJudgment("q2",{"f"},{"e"})})
        hashes = {i:i for i in "abcdef"}
        graph = components(data,hashes,{})
        self.assertEqual(graph['a'],graph['c'])
        self.assertNotEqual(graph['a'],graph['d'])
        hashes['d']=hashes['b']
        graph = components(data,hashes,{})
        self.assertEqual(len(set(graph.values())),1)
        with self.assertRaises(ValueError):
            make_manifest(data,{'a'},hashes,{},1,1,{},[])

    def test_frozen_selection_is_disjoint_and_detects_tampered_images_method_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for iid in 'abcdef': (root/iid).write_bytes(iid.encode())
            (root/'metadata').write_text('{}')
            data=SimpleNamespace(root_dir=root,corpus=[CorpusItem(i,str(root/i)) for i in 'abcdef'],
                queries=[CIRQuery('dev',['a'],[str(root/'a')],'edit',group_members=list('abc')),
                         CIRQuery('audit',['d'],[str(root/'d')],'edit',group_members=list('def'))],
                qrels={'dev':RelevanceJudgment('dev',{'b'},{'c'}),'audit':RelevanceJudgment('audit',{'e'},{'f'})})
            hashes={i:file_sha(root/i) for i in 'abcdef'}
            manifest=make_manifest(data,{'a'},hashes,{},1,42,{'prompt':'fixed'},
                                   [{'query_id':'dev','candidate_id':'b','known_label':'positive'}])
            manifest['metadata_sha256']={'metadata':file_sha(root/'metadata')}
            manifest['frozen_batch_policy']={}
            target=root/'selection.json';target.write_text(json.dumps(manifest))
            sha=file_sha(target)
            pairs,cal,_=load_selection(data,target,{'prompt':'fixed'},sha)
            self.assertEqual({p['query_id'] for p in pairs},{'audit'})
            self.assertEqual(cal[0]['query_id'],'dev')
            with self.assertRaises(ValueError): load_selection(data,target,{'prompt':'changed'},sha)
            with self.assertRaises(ValueError): load_selection(data,target,{'prompt':'fixed'},'bad')
            (root/'d').write_text('altered')
            with self.assertRaises(ValueError): load_selection(data,target,{'prompt':'fixed'},sha)

    def test_batch_completion_lengths_handle_eos_and_padding(self) -> None:
        self.assertEqual(completion_length([3,9,0,0],{9},0),2)
        self.assertEqual(completion_length([3,4,0,0],{9},0),2)
        self.assertEqual(completion_length([3,4,5],{9},0),3)

    def test_oom_splitting_preserves_order_and_accounts_failed_time(self) -> None:
        class OOM(Exception): pass
        failures=[]; cleaned=[]
        def generate(items):
            if len(items)>2: raise OOM()
            return [n*2 for n in items]
        chunks=list(adaptive_batches(list(range(7)),4,generate,OOM,lambda:cleaned.append(True),failures))
        self.assertEqual([i for chunk,_,_ in chunks for i in chunk],list(range(7)))
        self.assertEqual([o for _,out,_ in chunks for o in out],[i*2 for i in range(7)])
        self.assertTrue(failures and cleaned)
        self.assertTrue(all(f['seconds']>=f['cleanup_seconds']>=0 for f in failures))
        with self.assertRaises(OOM):
            list(adaptive_batches([1],1,lambda x:(_ for _ in ()).throw(OOM()),OOM,lambda:None,[]))


if __name__=='__main__': unittest.main()
