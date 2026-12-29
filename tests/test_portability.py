"""Offline release gate. Does not start a GPU worker or contact Hugging Face."""
import hashlib
import http.client
import io
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from arc import download, hardware, native, runtime, web
from benchmarks import replay

class DownloadResponse(io.BytesIO):
    def __init__(self,payload,status=200,header=""):
        super().__init__(payload)
        self.status=status
        self.headers={'Content-Range':header}

class Files(unittest.TestCase):
    def test_sources(self):
        base=download.ROOT
        tasks=json.loads((base/'windows/targets.json').read_bytes())
        self.assertEqual(len(tasks),139)
        for item in tasks:self.assertTrue((base/'windows/src'/item['path']).is_file(),item['path'])
        linux=json.loads((base/'linux/overlays.json').read_bytes())
        self.assertEqual(len(linux['plugins']),17)
        self.assertEqual(len(linux['objects']),5)
        for name in [*linux['objects'],*linux['plugins'].values()]:
            self.assertTrue((base/'linux'/name).is_file(),name)
        for name in ['index.html','app.js','chat.js','style.css','mark.svg']:
            self.assertTrue((base/'web'/name).is_file())

    def test_models(self):
        self.assertEqual(len(list(download.files("both"))),66)
        for slug,data in download.LOCK.items():
            self.assertRegex(data['revision'],r'^[a-f0-9]{40}$')
            self.assertIn('config.json',data['files'])
            self.assertIn('LICENSE',data['files'])
            for k,v in data['files'].items():
                self.assertNotIn("..",k)
                self.assertRegex(v['sha256'],r'^[a-f0-9]{64}$')
                self.assertGreater(v['size'],0)
        self.assertEqual(sum(1 for k in download.LOCK['bl-q4']['files'] if k.startswith('experts-L')),40)

    def test_resume(self):
        payload=b'testfile'
        sha=hashlib.sha256(payload).hexdigest()
        for mode in (200,206):
            with tempfile.TemporaryDirectory()as folder:
                path=Path(folder)/'x'
                (Path(folder)/'x.part').write_bytes(payload[:4])
                def get(req,timeout):
                    self.assertEqual(req.get_header('Range'),'bytes=4-')
                    return DownloadResponse(payload if mode==200 else payload[4:],mode,'bytes 4-7/8')
                download.fetch(path,'https://example.org/x',8,sha,lambda s:None,get)
                self.assertEqual(path.read_bytes(),payload)
                download.fetch(path,'https://example.org/x',8,sha,lambda s:None,None)
                with self.assertRaises(RuntimeError):download.fetch(path,'https://example.org/x',8,'00')
                self.assertEqual(path.read_bytes(),payload)

    def test_space_for_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            dest=root/'test'
            partial=root/'test.part'
            partial.write_bytes(b'abcd')
            items=[(dest,'https://example.org/test',8,'unused')]
            with patch.object(download,'MODELS',root), patch.object(download,'files',return_value=items), \
                 patch.object(download.shutil,'disk_usage') as usage, patch.object(download,'fetch') as fetch:
                usage.return_value.free=3
                with self.assertRaises(RuntimeError):
                    download.acquire('bl-mix',progress=lambda x:None)
                fetch.assert_not_called()
                usage.return_value.free=4
                download.acquire('bl-mix',progress=lambda x:None)
                fetch.assert_called_once()
            self.assertEqual(partial.read_bytes(),b'abcd')

    def test_ledger_results(self):
        rows=json.loads((download.ROOT/'benchmarks/windows-256k-ledger.json').read_bytes())
        self.assertEqual([r['trial'] for r in rows],[0,1])
        for r in rows:
            self.assertEqual((r['input'],r['output'],r['cached']),(261888,256,0))
            self.assertTrue(r['exact'] and r['ordered'] and r['found']==3)
            self.assertAlmostEqual(r['tokens_per_s'],255/(r['wall_s']-r['first_s']),delta=.003)

    def test_compiled_engine_receipt(self):
        data=replay.long_report()
        self.assertEqual(len(data),3)
        for row in data.values():
            self.assertGreater(row['tokens_per_s'],0)
            self.assertLess(row['ttft_s'],row['wall_s'])
        run=json.loads((download.ROOT/'benchmarks/windows-from-source.json').read_bytes())
        self.assertEqual(run['context'],262144)
        self.assertTrue(run['web_arithmetic'] and run['panel_ok'])
        self.assertTrue(run['b1']['windows_no_draft_match'])
        self.assertTrue(run['links_ok'] and run['drained'] and run['stopped'])

    def test_integrity(self):
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'weights'
            with self.assertRaises(RuntimeError):
                download.fetch(path,'https://example.org/x',3,'0'*64,lambda s:None,lambda *a,**k:DownloadResponse(b'bad'))
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                download.fetch(path,'https://example.org/x',3,'0'*64,lambda s:None,lambda *a,**k:DownloadResponse(b'a',206,'bytes 1-1/3'))

class Launch(unittest.TestCase):
    def test_multi_gpu(self):
        fmt="vendor=8086 device={} api=0 pci=0 bus={} LUID=0000000000000000 mem={}"
        rows=[fmt.format('4680',0,2**34),fmt.format('56a0',9,2**34),fmt.format('56a0',10,2**33),
              fmt.format('56a0',131,2**34),fmt.format('56a0',18,2**34)]
        cards=hardware.parse_devices('\n'.join(rows))
        self.assertEqual([c['bus'] for c in cards],[9,131,18])
        with self.assertRaises(ValueError):hardware.choose(cards,None)
        with self.assertRaises(ValueError):hardware.choose(cards,[9,10])
        c=hardware.choose(cards,[18,9])
        with patch.object(hardware,'probe',side_effect=[cards,c]):
            _,env=hardware.devices([9,18])
            self.assertEqual(env['ONEAPI_DEVICE_SELECTOR'],'level_zero:1,4')
            self.assertEqual(env['ARCLUME_PAIR'],'9,18')
        with patch.object(hardware,'probe',side_effect=[cards,c[:1]]):
            with self.assertRaises(RuntimeError):hardware.devices([9,18])
        self.assertEqual(hardware.choose(c,None),c)

    def test_arguments(self):
        for ctx in (4096,8192,16384,32768,65536,131072,262144):
            for is_windows in (True,False):
                with patch.object(native,'WIN',is_windows),patch.object(native,'RUNTIME',Path('build')),patch.object(Path,'is_file',return_value=True):
                    cmd,env=native.command(hardware.environment(),dict(runtime.DEFAULT,ctx=ctx),
                                            'bl-mix' if is_windows else 'bl-dblaze',18089)
                for key in ('--context','--kv-pool-tokens'):
                    self.assertEqual(cmd[cmd.index(key)+1],str(ctx))
                self.assertEqual(cmd[cmd.index('--host')+1],'127.0.0.1')
                self.assertEqual(cmd[cmd.index('--tp')+1],'2')
                self.assertEqual(cmd[cmd.index('--slots')+1],'1')
                if not is_windows:self.assertIn('libop842.so',env['LD_PRELOAD'])

    def test_input(self):
        for change in (dict(threads=True),dict(ctx=999),dict(temper=0),dict(ctx=4096,limit=4096),dict(top_p=0),dict(temperature=float('nan'))):
            with self.assertRaises(ValueError):runtime.validate(dict(runtime.DEFAULT,**change))
    def test_ledgers(self):
        from benchmarks.ledger import prompt
        for capacity in (32768,65536,131072,262144):
            for i in (0,1):
                text,keys=prompt(capacity,i)
                self.assertTrue(all(k in text for k in keys))
    def test_bench(self):
        values=replay.report()
        self.assertAlmostEqual(values['2b']['Windows 250'],254.71436,4)
        self.assertAlmostEqual(values['3a']['Windows 250'],221.40953,4)
        self.assertAlmostEqual(values['b842b']['Linux S842'],248.26984,4)
        for name,n in [('b',18),('a',52)]:
            cases=[json.loads(x)for x in (replay.HERE/(name+'.jsonl')).read_text('utf8').splitlines()]
            self.assertEqual(len(cases),n)

class HTTP(unittest.TestCase):
    def test_local(self):
        with tempfile.TemporaryDirectory() as td,patch.object(runtime,'ROOT',Path(td)),patch.object(runtime.Engine,'watch'):
            engine=runtime.Engine(None,18089,'bl-mix')
            with web.create(engine,0) as panel:
                thread=threading.Thread(target=panel.serve_forever,daemon=True)
                thread.start()
                try:
                    def call(path,data=None,headers=None):
                        c=http.client.HTTPConnection('127.0.0.1',panel.server_port,timeout=5)
                        body=None if data is None else json.dumps(data)
                        c.request('GET' if body is None else 'POST',path,body,headers or {})
                        r=c.getresponse()
                        result=r.status,r.read().decode()
                        c.close()
                        return result
                    key=re.search('name="arc" content="([^"]+)"',call('/')[1])[1]
                    h={'X-Arclume':key,'Content-Type':'application/json'}
                    self.assertEqual(call('/api/state')[0],200)
                    self.assertEqual(call('/../../models.lock.json')[0],404)
                    self.assertEqual(call('/api/save',{},dict(h,Origin='https://example.org'))[0],403)
                    self.assertEqual(call('/api/state',headers={'Host':'bad.invalid'})[0],403)
                    self.assertEqual(call('/api/stop',{})[0],403)
                    self.assertEqual(call('/api/save',{},h)[0],400)
                    long=dict(runtime.DEFAULT,ctx=262144)
                    self.assertEqual(call('/api/save',long,h)[0],200)
                    self.assertEqual(json.loads(call('/api/state')[1])['config'],long)
                    self.assertEqual(json.loads(engine.path.read_bytes()),long)
                    with patch.object(runtime,'generate',side_effect=lambda p,s,c,d,progress:(d('弧光'),{'tokens':2})[1]):
                        engine.status='ready'
                        engine.loaded=long
                        rows=call('/api/chat',{'prompt':'hi'},h)[1].splitlines()
                        self.assertEqual(json.loads(rows[0])['delta'],'弧光')
                        self.assertEqual(json.loads(rows[1])['result']['tokens'],2)
                        self.assertEqual(engine.status,'ready')
                finally:
                    panel.shutdown()
                    thread.join()
                    engine.close()

if __name__=='__main__':unittest.main()
