"""Run the dual-A770 engine without the panel, gateway or saved panel settings."""
import argparse
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arc import download as dl
from arc.hardware import BASE, PLATFORM, RUNTIME, SERVER, WIN, devices, environment, probe
from arc.native import CONTEXTS, NativeEngine, command

MODEL = "qwen4-35b-a3b"


def buses(value):
    ids = tuple(map(int, value.split(',')))
    if len(set(ids)) != 2 or len(ids) != 2 or min(ids) < 0 or max(ids) > 255:
        raise argparse.ArgumentTypeError("Specify two distinct decimal PCI buses, e.g. 3,7")
    return ids


def prepare(a, draft, *, panel=False):
    """Build and provision identically for both entry points, except the chat counter."""
    if a.action == 'models':
        dl.acquire(draft, a.verify, a.metadata_only)
    elif a.action == 'setup':
        if WIN:
            dl.setup_windows()
        else:
            print("Install the prerequisites from linux/README.md, then run python3 engine.py build")
    elif a.action == 'build':
        env = dict(os.environ, ARCLUME_JOBS=str(a.jobs), ARCLUME_PYTHON=sys.executable,
                   ARCLUME_PANEL='1' if panel else '0')
        if WIN:
            from windows.tools import driver
            selected = driver.stage()
            env['ARCLUME_DRIVER_IGC'] = '1' if selected else '0'
            print("AOT backend:", "installed driver" if selected else "oneAPI toolkit", flush=True)
        cmd = ['cmd.exe', '/d', '/c', 'build.cmd'] if WIN else ['bash', 'build.sh']
        return subprocess.call(cmd, cwd=PLATFORM, env=env)
    elif a.action == 'doctor':
        inv = dl.inventory(draft)
        print("System:", sys.platform, "Python:", sys.version.split()[0])
        print("Model directory:", dl.MODELS)
        print("Weights (size check):", round(inv["installed"]/2**30, 2), "/",
              round(inv["total"]/2**30, 2), "GiB")
        print("Engine:", SERVER, "OK" if SERVER.is_file() else "not built")
        if inv['missing']:
            print("Missing or wrong size:", len(inv['missing']), "files, first:", inv['missing'][0])
        print("16GB Arc A770 buses:", [x['bus'] for x in probe(environment())])
        pair, _ = devices(a.gpus)
        print("Selected:", [x['bus'] for x in pair])
        if WIN and not (RUNTIME / 'sensor.exe').is_file():
            raise RuntimeError('Missing sensor.exe. Rebuild the Windows engine.')
        command(BASE['env'], dict(ctx=32768, threads=6), draft, 18089)
        return 0 if SERVER.is_file() and not inv['missing'] else 1
    else:
        raise ValueError('Unknown preparation step')
    return 0


def smoke(port):
    """Check the model ID first. Never send credentials or a user prompt."""
    def call(method, path, payload=None):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=120)
        try:
            body = json.dumps(payload).encode() if payload is not None else None
            conn.request(method, '/v1/' + path, body, {'Content-Type': 'application/json'})
            r = conn.getresponse()
            if r.status != 200:
                raise RuntimeError(f'{path} returned HTTP {r.status}')
            return json.load(r)
        finally:
            conn.close()

    if not any(row.get('id') == MODEL for row in call('GET', 'models')['data']):
        raise RuntimeError('Unexpected model on the local port')
    data = call('POST', 'chat/completions', {
        "model": MODEL, "messages": [{"role": "user", "content": "Return only the sum of 2 and 3."}],
        "temperature": 0, "max_tokens": 32, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False}
    })
    answer = data['choices'][0]['message']['content']
    if not isinstance(answer, str) or not answer.strip() or data['usage']['completion_tokens'] < 1:
        raise RuntimeError('Empty generation')
    print(json.dumps({"ok": True, "model": MODEL, "text": answer, "usage": data['usage']}))


def run(engine):
    try:
        while engine.issue == '检测设备中':
            time.sleep(.2)
        engine.start()
        announced = False
        while engine.status != 'off':
            if engine.status == 'ready' and not announced:
                print(f"READY http://127.0.0.1:{engine.port}/v1", flush=True)
                announced = True
            time.sleep(.5)
        raise RuntimeError(engine.note)
    finally:
        engine.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    sub.add_parser('setup', help='Install pinned Windows build tools locally')
    build = sub.add_parser('build', help='Build the native engine and hardware helpers')
    build.add_argument('--jobs', type=int, default=2)
    models = sub.add_parser('models', help='Download and verify locked model files')
    models.add_argument('--verify', action='store_true', help='Read only, verify SHA-256')
    models.add_argument('--metadata-only', action='store_true', help='Skip safetensors')
    doctor = sub.add_parser('doctor', help='Check dependencies, model sizes and device selection')
    plan = sub.add_parser('plan', help='Print resolved profile as JSON, no network or GPU access')
    serve = sub.add_parser('serve', help='Start only the loopback inference endpoint')
    check = sub.add_parser('smoke', help='Send a fixed short request to an existing native engine')
    for cmd in (models, doctor, plan, serve):
        drafts = ['mix', 'dblaze'] + (['both'] if cmd is models else [])
        cmd.add_argument('--draft', choices=drafts, default='mix' if WIN else 'dblaze')
        cmd.add_argument('--models-dir', type=Path, default=dl.MODELS)
    for cmd in (doctor, plan, serve):
        cmd.add_argument('--gpus', type=buses, default=os.getenv('ARCLUME_GPUS'),
                         help='Two decimal PCI bus numbers, separated by a comma')
    for cmd in (plan, serve, check):
        cmd.add_argument('--port', type=int, default=18089)
    for cmd in (plan, serve):
        cmd.add_argument('--ctx', type=int, choices=CONTEXTS, default=32768)
        cmd.add_argument('--threads', type=int, default=6)
        cmd.add_argument('--policy', type=int, choices=(0, 1, 2, 3),
                         help='Windows Mix ranking: 0 off, 1 sampling, 2 greedy, 3 both')
    a = p.parse_args(argv)
    if not 1024 <= getattr(a, 'port', 18089) <= 65535:
        p.error('Use a port in 1024..65535')
    if not 1 <= getattr(a, 'jobs', 2) <= 16 or not 2 <= getattr(a, 'threads', 6) <= 32:
        p.error('Use 1..16 build jobs and 2..32 threads')
    if a.action == 'smoke':
        smoke(a.port)
        return 0
    if hasattr(a, 'models_dir'):
        dl.MODELS = a.models_dir.expanduser().resolve()
    draft = {'mix': 'bl-mix', 'dblaze': 'bl-dblaze', 'both': 'both'}.get(getattr(a, 'draft', None))
    if a.action in ('models', 'setup', 'build', 'doctor'):
        return prepare(a, draft)
    config = dict(ctx=a.ctx, threads=a.threads)
    args, profile = command(BASE['env'], config, draft, a.port, policy=a.policy, check_files=False)
    if a.action == 'plan':
        print(json.dumps(dict(platform=PLATFORM.name, model=MODEL, draft=draft, config=config,
                              pci_buses=a.gpus, base_url=f'http://127.0.0.1:{a.port}/v1',
                              argv=args, profile=profile,
                              revisions={n: dl.LOCK[n]['revision'] for n in ('bl-q4', draft)}),
                         indent=2))
        return 0

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    run(NativeEngine(a.gpus, a.port, draft, config=config, policy=a.policy))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
