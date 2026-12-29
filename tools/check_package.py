"""Verify both archives and execute the host's CLI from a fresh extraction."""
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def verify(folder):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip()
    for platform, other in [('windows','linux'), ('linux','windows')]:
        path = folder/f'Arclume-{platform}-source.zip'
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError('CRC error')
            if any(not n.startswith('Arclume/') or '..' in Path(n).parts for n in z.namelist()):
                raise ValueError('Unexpected archive entry')
            z.extractall(tmp)
            root = Path(tmp)/'Arclume'
            if (root/'SOURCE_COMMIT').read_text().strip() != commit:
                raise ValueError('Wrong source revision')
            if {x.name for x in root.iterdir() if x.is_dir()} != {platform, 'arc', 'licenses'}:
                raise ValueError('Expected a single platform')
            for omit in (other, 'arc/count.cpp', 'arc/gateway.py', 'arc/web.py', 'web',
                         'arc/runtime.py', 'arclume.py', 'windows/tools/lan-cert.ps1', '.local', 'models'):
                if (root/omit).exists():
                    raise ValueError('Unexpected ' + omit)
            for doc in [*root.glob('*.md'), root/platform/'README.md']:
                for target in re.findall(r'\]\(([^ )]+)\)', doc.read_text('utf8')):
                    name = target.split('#', 1)[0]
                    if name and '://' not in name and not (doc.parent/name).exists():
                        raise ValueError(f'Missing {target} linked from {doc.name}')
            paths = [root/'.gitignore', root/platform/'README.md', root/'DEPLOY.md', root/'LICENSE', root/'models.lock.json']
            if platform == 'windows':
                paths += [root/'windows/src'/t['path'] for t in json.loads((root/'windows/targets.json').read_bytes())]
                paths += [root/'windows'/f for f in ('build.cmd', 'tools/vram.py', 'tools/oneapi-lock.json')]
            else:
                overlay = json.loads((root/'linux/overlays.json').read_bytes())
                paths += [root/'linux'/f for f in (*overlay['objects'], *overlay['plugins'].values(),
                                                  'build.sh','src/b-line/CMakeLists.txt')]
            for f in paths:
                if not f.is_file():
                    raise FileNotFoundError(str(f.relative_to(root)))
            if (os.name == 'nt') == (platform == 'windows'):
                env = {k:v for k,v in os.environ.items() if not k.startswith(('ARCLUME_', 'PYTHONPATH'))}
                def run(*args):
                    return subprocess.check_output([sys.executable, '-I', '-B', str(root/'engine.py'), *args],
                                                   cwd=tmp, env=env)
                plan = json.loads(run('plan'))
                if plan['platform'] != platform or plan['config']['ctx'] != 32768:
                    raise ValueError('Unexpected engine plan')
                for command in ('build','models','doctor','serve','smoke'):
                    run(command, '--help')
                if (root/'.local').exists():
                    raise ValueError('Read-only command created local state')
            print(platform, len(paths), 'checked paths', hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'dist')
