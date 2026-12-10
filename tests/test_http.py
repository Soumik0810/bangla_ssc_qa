import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
import urllib.error
from bnqa.config import ROOT

class HTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        with socket.socket() as s:s.bind(('127.0.0.1',0));cls.port=s.getsockname()[1]
        cls.base=f'http://127.0.0.1:{cls.port}'
        cls.proc=subprocess.Popen([sys.executable,'-m','bnqa.cli','serve','--port',str(cls.port),'--demo'],cwd=ROOT,
            env=dict(os.environ,BNQA_HOME=cls.tmp.name),stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        for _ in range(400):
            try:cls.state=cls.request('/api/state');break
            except urllib.error.URLError:time.sleep(.05)
        else:raise RuntimeError('Server startup failed')
    @classmethod
    def tearDownClass(cls):cls.proc.terminate();cls.proc.wait(timeout=10);cls.proc.stderr.close();cls.tmp.cleanup()
    @classmethod
    def request(cls,path,data=None,token=True,origin=None):
        headers={}
        if data is not None:
            headers={'Content-Type':'application/json'}
            if token:headers['X-BNQA-Token']=cls.state['token']
        if origin:headers['Origin']=origin
        req=urllib.request.Request(cls.base+path,data=None if data is None else json.dumps(data).encode(),headers=headers)
        with urllib.request.urlopen(req,timeout=10) as r:return json.load(r)
    def test_post_requires_token(self):
        with self.assertRaises(urllib.error.HTTPError) as e:self.request('/api/sample',{},token=False)
        self.assertEqual(e.exception.code,403)
    def test_cross_origin_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as e:self.request('/api/state',origin='https://example.org')
        self.assertEqual(e.exception.code,403)
    def test_demo_end_to_end(self):
        ds=self.request('/api/sample',{})['id']
        def run(action,c):
            ident=self.request('/api/jobs',{'action':action,'config':c})['id']
            for _ in range(400):
                j=self.request('/api/job/'+ident)
                if j['status'] not in ('running','queued'):return j
                time.sleep(.05)
            self.fail('Job timeout')
        ix=run('index',{'dataset':ds})
        self.assertEqual(ix['status'],'completed')
        out=run('chat',{'dataset':ds,'index':ix['result']['id'],'model':'qwen3_06b','mode':'rag_raw','question':'2x কত'})
        self.assertTrue(out['result']['demo']);self.assertTrue(out['result']['sources'])
        fail=run('train',{'dataset':ds,'model':'qwen3_06b'})
        self.assertEqual(fail['status'],'failed');self.assertIn('Demo mode',fail['result']['error'])
    def test_frontend_served(self):
        with urllib.request.urlopen(self.base) as r:
            text=r.read().decode();self.assertIn('Fine-tune with LoRA',text);self.assertIn('default-src',r.headers['Content-Security-Policy'])

if __name__=='__main__':unittest.main()
