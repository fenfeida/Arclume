import copy
import json
import tempfile
import unittest
from pathlib import Path

from arc.gateway import body_for_proxy
from arc.thinking import DEFAULT, LEVELS, Thinking, harness_yaml

CHAT = '/v1/chat/completions'


class ThinkingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = Thinking(self.folder)

    def request(self, **data):
        return json.loads(body_for_proxy(data, CHAT, self.settings))

    def test_live_selection_and_restore(self):
        for name, budgets in [('fast', [1024, 4096, 8192]), ('balanced', [2048, 8192, 16384]),
                              ('deep', [4096, 16384, 24576])]:
            info = self.settings.info()
            self.settings.save(dict(info['config'], active=name), info['revision'])
            for level, budget in zip(['low','medium','high'], budgets):
                result = self.request(reasoning_effort=LEVELS[level], max_tokens=32768)
                self.assertEqual(result['thinking_token_budget'], budget)
                self.assertEqual(self.settings.info()['last']['level'], level)
                self.assertEqual(self.settings.info()['last']['profile'], name)
        loaded = Thinking(self.folder)
        self.assertEqual(loaded.info()['config']['active'], 'deep')
        self.assertIsNone(loaded.info()['last'])
        self.assertEqual(loaded.info()['revision'], 3)

    def test_off_and_unaffected_paths(self):
        for off in ('off', 'none', 'disabled'):
            r = self.request(reasoning_effort=off, thinking_token_budget=2048)
            self.assertFalse(r['enable_thinking'])
            self.assertNotIn('thinking_token_budget', r)
        self.assertNotIn('thinking_token_budget', self.request(reasoning_effort='high', enable_thinking=False))
        self.assertFalse(self.request()['enable_thinking'])
        self.assertNotIn('temperature', self.request())
        for path in ('/v1/completions', '/v1/responses'):
            data = dict(reasoning={'effort':'high'})
            self.assertEqual(body_for_proxy(data.copy(), path, self.settings), body_for_proxy(data.copy(), path))

    def test_limits_sampling_and_privacy(self):
        r = self.request(reasoning_effort='high', max_completion_tokens=1024,
                         messages=[dict(role='user', content='user-private-prompt')], temperature=0)
        self.assertEqual(r['temperature'], 0)
        self.assertEqual(r['thinking_token_budget'], 768)
        self.assertNotIn('user-private-prompt', json.dumps(self.settings.info()))
        r = self.request(reasoning={'effort':'xhigh'}, thinking_token_budget=128)
        self.assertEqual(r['thinking_token_budget'], 128)
        r = self.request(reasoning_effort='low', thinking_token_budget=10000)
        self.assertEqual(r['thinking_token_budget'], 2048)
        r = self.request(chat_template_kwargs={'reasoning_effort':'high'})
        self.assertNotIn('enable_thinking', r)
        self.assertEqual(r['thinking_token_budget'], 8192)
        with self.assertRaises(ValueError):
            self.request(reasoning_effort='low', thinking_token_budget=True)

    def test_custom_values_and_validation(self):
        for key, val in [('temperature', float('nan')), ('low', True), ('high', 1024),
                         ('medium', 0), ('top_k', 513), ('top_p', -1), ('reserve', 0)]:
            cfg = copy.deepcopy(DEFAULT)
            cfg['profiles']['fast'][key] = val
            with self.assertRaises(ValueError):
                self.settings.save(cfg, 0)
        cfg = copy.deepcopy(DEFAULT)
        cfg['profiles']['balanced'].update(medium=7091, temperature=0.5, top_k=33, top_p=0.8)
        self.settings.save(cfg, 0)
        with self.assertRaises(ValueError):
            self.settings.save(DEFAULT, 0)
        r = self.request(reasoning_effort='high')
        self.assertEqual((r['thinking_token_budget'],r['temperature'],r['top_k'],r['top_p']), (7091,0.5,33,0.8))
        self.assertEqual(Thinking(self.folder).info()['config'], cfg)
        self.assertNotEqual(cfg, DEFAULT)

    def test_harness_template(self):
        text = harness_yaml('http://127.0.0.1:18090/v1')
        self.assertNotIn('thinkingBudgets:', text)
        self.assertNotIn('thinkingTokenBudgetField:', text)
        for label, value in LEVELS.items():
            self.assertIn(f'{label}: {value}', text.replace('"',''))
