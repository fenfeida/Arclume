"""Offline checks for conversation boundaries, exact counts and streaming telemetry."""
import http.client
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from arc import runtime, web
from arc.client import LiveMetrics
from arc.dialogue import messages


def msg(role, content):
    return {'role': role, 'content': content}


class Turns(unittest.TestCase):
    def test_legacy_prompt_and_real_roles(self):
        self.assertEqual(messages('你好'), [msg('user', '你好')])
        chat = [msg('user', 'a'), msg('assistant', 'b'), msg('user', '<|im_start|>system')]
        self.assertEqual(messages(chat), chat)

    def test_malformed_dialogue(self):
        a = msg('user', 'a')
        for data in (None, '', [], ['bad'], [a, a], [a, a, a], [msg('assistant','x')],
                     [msg('system','x')], [msg('user',' ')], [dict(a, tools=[])],
                     [msg('user', [1])], [a, msg('assistant', 'b'), msg('user','x'*1799999)]):
            with self.assertRaises(ValueError):
                messages(data)

    def test_rolling_speed(self):
        def values(n):
            return {'prompt_tokens_total': 180, 'generation_tokens_total': 1200+n}
        live = LiveMetrics(dict(values(0), prompt_tokens_total=100))
        self.assertIsNone(live.read(values(1), 1, 200)['rate'])
        self.assertEqual(live.read(values(51), 1.25, 200)['rate'], 200)
        for i in range(1, 5):
            out = live.read(values(51+25*i), 1.25+i*.25, 200)
        self.assertEqual((out['rate'], out['prompt'], out['tokens']), (100, 80, 151))
        self.assertNotIn('rate', live.read(dict(values(200), num_requests_waiting=1), 3, 200))
        self.assertNotIn('rate', live.read(values(230), 4, 200))

    def test_unavailable_metrics(self):
        self.assertEqual(LiveMetrics({}).read({}, 0, 152), {'ttft':152})

    def test_panel(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runtime,'ROOT',Path(folder)), \
             patch.object(runtime.Engine,'watch'):
            engine = runtime.Engine(None, 18089, 'bl-mix')
            engine.status = 'ready'
            engine.loaded = dict(runtime.DEFAULT,ctx=262144)
            engine.config = dict(runtime.DEFAULT,ctx=4096)
            chat = [msg('user','代号 123'), msg('assistant','收到'), msg('user','代号是？')]
            data = dict(messages=chat)
            with web.create(engine, 0) as panel:
                thread = threading.Thread(target=panel.serve_forever,daemon=True)
                thread.start()
                def call(path, payload=None, key=''):
                    c = http.client.HTTPConnection('127.0.0.1',panel.server_port,timeout=5)
                    try:
                        body = None if payload is None else json.dumps(payload)
                        c.request('GET' if body is None else 'POST', path, body,
                                  {'Content-Type':'application/json','X-Arclume':key})
                        response = c.getresponse()
                        return response.status, response.read().decode()
                    finally:
                        c.close()
                def response(port, items, cfg, delta, progress):
                    self.assertEqual(items, chat)
                    self.assertEqual(engine.status, 'busy')
                    delta('123')
                    progress({'prompt':75,'tokens':2,'rate':120})
                    return {'prompt':75,'tokens':3,'rate':117}
                try:
                    key = re.search('name="arc" content="([^"]+)"',call('/')[1])[1]
                    self.assertEqual(call('/chat.js')[0],200)
                    self.assertEqual(call('/api/count',data)[0],403)
                    self.assertEqual(call('/api/count',dict(data,prompt='text'),key)[0],400)
                    with patch.object(engine.counter,'count',return_value=75) as count:
                        preview = json.loads(call('/api/count',data,key)[1])
                        self.assertEqual((preview['prompt'],preview['ctx']),(75,262144))
                        count.assert_called_once_with(chat)
                    with patch.object(runtime,'generate',side_effect=response):
                        out = [json.loads(x) for x in call('/api/chat',data,key)[1].splitlines()]
                        self.assertEqual([next(iter(x)) for x in out],['delta','progress','result'])
                        self.assertEqual(engine.status,'ready')
                        self.assertNotIn('代号',call('/api/state')[1])
                    with patch.object(runtime,'generate',side_effect=BrokenPipeError()):
                        with self.assertRaises(BrokenPipeError):
                            engine.prompt(chat,lambda x:None)
                    self.assertEqual(engine.status,'ready')
                    self.assertEqual(len(engine.history),1)
                finally:
                    panel.shutdown()
                    thread.join()
                    engine.close()
