import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from arc import hardware, native, runtime
from benchmarks import agent, replay, report
from calibration.reproduce import verify
import engine


class Headless(unittest.TestCase):
    def test_plan_is_offline_and_contains_only_profile_settings(self):
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run([sys.executable, '-B', str(hardware.ROOT/'engine.py'),
                                   'plan', '--ctx', '262144', '--threads', '7', '--gpus', '3,7'],
                                  cwd=td, env=dict(os.environ, PRIVATE_TEST_MARKER='do-not-print-this'),
                                  check=True, capture_output=True, text=True)
        self.assertNotIn('do-not-print-this', proc.stdout)
        info = json.loads(proc.stdout)
        self.assertEqual(info['pci_buses'], [3, 7])
        self.assertEqual(info['profile']['OMP_NUM_THREADS'], '7')
        self.assertEqual(info['argv'][info['argv'].index('--context')+1], '262144')
        self.assertNotIn('--thinking-budget-table', info['argv'])
        self.assertEqual(info['base_url'], 'http://127.0.0.1:18089/v1')

    def test_engine_does_not_read_panel_settings_or_create_keys(self):
        with tempfile.TemporaryDirectory() as td, patch.object(native.NativeEngine, 'watch'):
            path = Path(td)/'.local'
            path.mkdir()
            (path/'settings.json').write_text(json.dumps(dict(runtime.DEFAULT, ctx=131072)))
            core = native.NativeEngine(None, 18189, 'bl-mix', config=dict(ctx=32768, threads=6),
                                       base=Path(td))
            try:
                self.assertEqual(core.config, {'ctx': 32768, 'threads': 6})
                self.assertEqual(core.options, ())
                self.assertFalse((path/'api').exists())
            finally:
                core.close()

    def test_policies_are_explicit(self):
        cfg = dict(threads=6, ctx=32768)
        with patch.object(native, 'WIN', True):
            for level in range(4):
                args, env = native.command({}, cfg, 'bl-mix', 18089, policy=level)
                self.assertEqual(env['S842_POLICY'], str(level))
                self.assertEqual(args[args.index('--kv-lend')+1], 'off')
                self.assertNotIn('S842_BOOT_CACHE_MIB', env)
            self.assertEqual(native.command({}, cfg, 'bl-mix', 18089)[1]['S842_POLICY'], '3')
            self.assertEqual(native.command({}, cfg, 'bl-dblaze', 18089)[1]['S842_POLICY'], '0')
            with self.assertRaises(ValueError):
                native.command({}, cfg, 'bl-dblaze', 18089, policy=3)
        with patch.object(native, 'WIN', False):
            with self.assertRaises(ValueError):
                native.command({}, cfg, 'bl-mix', 18089, policy=2)

    def test_headless_and_panel_build(self):
        with patch.object(engine, 'WIN', False), patch.object(engine.subprocess, 'call', return_value=0) as call:
            for panel in (False, True):
                engine.prepare(type('Args', (), dict(action='build', jobs=1)), None, panel=panel)
                self.assertEqual(call.call_args.kwargs['env']['ARCLUME_PANEL'], str(int(panel)))

    def test_reference_order(self):
        cases = replay.cases_for('b', 'linux')
        with (replay.HERE/'linux-requests.csv').open(encoding='utf8') as f:
            kinds = [x['kind'] for x in csv.DictReader(f) if x['tag']=='b842b']
        self.assertEqual(kinds, [r['kind'].rsplit('-', 1)[0] for r in cases])
        self.assertEqual(sorted(r['kind'] for r in cases),
                         sorted(r['kind'] for r in replay.cases_for('b')))
        self.assertNotIn('Linux S842', replay.report()['1b'])
        self.assertNotIn('Linux S842', replay.report()['2b'])

    def test_recordings(self):
        self.assertEqual(report.calculate(), report.read('summary.json'))
        receipts = report.read('native/receipts.json')
        for run in receipts['runs'].values():
            self.assertEqual(run['link_errors'], [0]*6)
            self.assertTrue(run['pool_drained'])
        self.assertEqual(receipts['windows_exe_sha256'], report.read('windows-from-source.json')['sha256'])
        verify()

    def test_edit_validation(self):
        self.assertFalse(agent.inspect_code('edit', agent.MODULE)['expected_edit'])
        fixed = agent.MODULE.replace('total <= threshold', 'total < threshold')
        self.assertTrue(agent.inspect_code('edit', fixed)['expected_edit'])
        self.assertFalse(agent.inspect_code('edit', fixed + '\nraise Exception()')['expected_edit'])
        self.assertFalse(agent.inspect_code('write', 'def unfinished(')['syntax'])


if __name__ == '__main__':
    unittest.main()
