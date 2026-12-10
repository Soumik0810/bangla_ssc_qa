import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from bnqa import config
from bnqa.data import prepare, split_rows, normalize, load_rows
from bnqa.retrieval import build_index, Retriever, tokens
from bnqa.metrics import scores
from bnqa.engine import training_example
from bnqa.workflow import infer, benchmark, validate

class Core(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = config.STATE; config.STATE = Path(self.tmp.name)
        self.ds = prepare(config.ROOT/'data'/'sample.json')['id']
    def tearDown(self): config.STATE = self.old; self.tmp.cleanup()
    def test_unicode_math_preserved(self):
        s = 'বাংলা x² − √৯ = ০; ∈ ℝ'
        self.assertEqual(normalize(s), s)
        self.assertIn('বাংলা', tokens(s))
        self.assertNotEqual(tokens('x²'), tokens('x³'))
        self.assertIn('_', tokens('x_1'))
    def test_source_groups_disjoint(self):
        sets = [set(r['source_id'] for r in split_rows(self.ds,s)) for s in ['train','validation','test']]
        self.assertFalse(sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2])
        self.assertEqual(sum(len(split_rows(self.ds,s)) for s in ['train','validation','test']),30)
    def test_split_reproducible(self): self.assertEqual(self.ds,prepare(config.ROOT/'data'/'sample.json')['id'])
    def test_index_excludes_held_out(self):
        ix=build_index(self.ds); r=Retriever(ix['id'],self.ds)
        held=set(x['id'] for s in ['validation','test'] for x in split_rows(self.ds,s))
        self.assertFalse(held & set(x['row_id'] for x in r.docs))
        q=split_rows(self.ds,'train')[0]
        self.assertEqual(r.search(q['question'],1)[0]['row_id'],q['id'])
    def test_wrong_dataset_index_rejected(self):
        ix=build_index(self.ds)
        with self.assertRaises(ValueError): Retriever(ix['id'],'wrong')
    def test_demo_clearly_labeled(self):
        ix=build_index(self.ds)
        out=infer(dict(dataset=self.ds,index=ix['id'],model='qwen3_06b',mode='raw',question='2x কত'),demo=True)
        self.assertTrue(out['demo']); self.assertNotIn('token_f1',out); self.assertIn('No LLM',out['answer'])
    def test_path_traversal_rejected(self):
        for x in ['../secret','a/b','a\\b','', '/tmp/x']:
            with self.assertRaises(ValueError): config.location('runs',x)
    def test_metrics_bengali(self):
        x=scores('মান ৫','মান ৫');self.assertEqual(x['exact_match'],1);self.assertEqual(x['token_f1'],1)
        self.assertEqual(scores('x = 3','x = 4')['exact_match'],0)
    def test_final_exact_is_not_symbolic_equivalence(self):
        self.assertEqual(scores('<final>1/2</final>','', '0.5')['final_answer_exact'],0)
        self.assertEqual(scores('<final>0.5</final>','', '0.5')['final_answer_exact'],1)
    def test_generation_limits(self):
        with self.assertRaises(ValueError): validate({'max_new_tokens':0})
        with self.assertRaises(ValueError): validate({'epochs':1.5})
    def test_duplicate_question_stays_together(self):
        rows=json.loads((config.ROOT/'data'/'sample.json').read_text())
        rows[4]['Question_OCR']=rows[0]['Question_OCR']
        f=config.STATE/'dup.json';f.write_text(json.dumps(rows))
        ds=prepare(f)['id']; seen=[]
        for split in ['train','validation','test']:
            if any(r['id'] in {'sample_01','sample_05'} for r in split_rows(ds,split)): seen.append(split)
        self.assertEqual(len(seen),1)
    def test_bad_rows_reported(self):
        rows=json.loads((config.ROOT/'data'/'sample.json').read_text());rows.append({'Question_OCR':'x'})
        f=config.STATE/'bad.json';f.write_text(json.dumps(rows));m=prepare(f)
        self.assertEqual(len(m['rejected_rows']),1)
    def test_one_source_rejected(self):
        rows=json.loads((config.ROOT/'data'/'sample.json').read_text())
        for r in rows:r['source_id']='same'
        f=config.STATE/'one.json';f.write_text(json.dumps(rows))
        with self.assertRaises(ValueError):prepare(f)
    def test_csv_columns(self):
        f=config.STATE/'data.csv';f.write_text('Question_OCR,Answer_OCR\nবাংলা,English\n',encoding='utf-8')
        self.assertEqual(load_rows(f)[0]['Question_OCR'],'বাংলা')
    def test_jsonl(self):
        f=config.STATE/'a.jsonl';f.write_text('{"question":"x","answer":"y"}\n')
        self.assertEqual(load_rows(f)[0]['answer'],'y')
    def test_xlsx_optional(self):
        try: import openpyxl
        except ImportError: self.skipTest('openpyxl not installed')
        b=openpyxl.Workbook();s=b.active;s.append(['Question_OCR','Answer_OCR']);s.append(['বাংলা','x²'])
        p=config.STATE/'a.xlsx';b.save(p);self.assertEqual(load_rows(p)[0]['Answer_OCR'],'x²')
    def test_answer_only_labels_and_no_truncation(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kw):
                prompt='USER:'+messages[0]['content']+'\nASSISTANT:'
                return prompt if len(messages)==1 else prompt+messages[1]['content']+'<end>'
            def __call__(self,s,**kw):return {'input_ids':[ord(c) for c in s]}
        row={'question':'প্রশ্ন','answer':'উত্তর'}
        item=training_example(Tokenizer(),row,2000)
        self.assertIn(-100,item['labels']); self.assertEqual(item['labels'][-1],ord('>'))
        self.assertIsNone(training_example(Tokenizer(),row,10))
    def test_benchmark_reports_skips(self):
        c={'dataset':self.ds,'models':['qwen3_06b'],'modes':['finetuned'],'limit':1}
        out=benchmark(c);self.assertEqual(out['results'][0]['status'],'skipped')
        self.assertEqual(out['completed_combinations'],0)
        self.assertTrue((config.location('reports',out['id'])/'summary.csv').exists())
    def test_all_combinations_orchestration_with_test_double(self):
        # Fake engine tests wiring only. Its scores are not model benchmarks.
        class FakeEngine:
            def generate(self,model,mode,question,*args,**kw):
                return {'answer':'test double', 'sources':[], 'generation_seconds':1, 'load_seconds':0,
                        'output_tokens':2,'tokens_per_second':2,'peak_gpu_gib':None,'hit_output_limit':False,'takeaways':[]}
            def unload(self):pass
        for model in config.MODELS:
            config.write_json(config.location('runs','test_'+model)/'manifest.json',
              {'id':'test_'+model,'model':model,'dataset':self.ds,'status':'completed'})
        ix=build_index(self.ds)
        with patch('bnqa.workflow.Engine',FakeEngine):
            out=benchmark({'dataset':self.ds,'index':ix['id'],'limit':1})
        self.assertEqual(out['completed_combinations'],4*len(config.MODELS))
        full=config.read_json(config.location('reports',out['id'])/'manifest.json')
        self.assertEqual(len({r['predictions'][0]['id'] for r in full['results']}),1)
        self.assertNotIn('predictions',out['results'][0])  # job results stay small
        self.assertTrue(any('tied' in t or 'Tie' in t or 'winner' in t for t in out['takeaways']))

if __name__=='__main__':unittest.main()
