"""Create two reproducible, single-platform engine source archives from committed files."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMMON = ('.gitignore', 'engine.py', 'arc/__init__.py', 'arc/download.py', 'arc/base.json',
          'arc/hardware.py', 'arc/native.py', 'models.lock.json', 'DEPLOY.md',
          'LICENSE', 'NOTICE', 'THIRD_PARTY.md', 'UPSTREAM-CHANGES.md', 'licenses')
OMIT = {'windows/tools/lan-cert.ps1', 'windows/count.cmd'}
BLOCKED = {'.exe', '.bin', '.key', '.pem', '.env', '.pfx', '.log', '.safetensors', '.dll', '.lib'}


def git(*cmd):
    return subprocess.check_output(['git', *cmd], cwd=ROOT)


def package(destination):
    destination = Path(destination)
    destination.mkdir(exist_ok=True, parents=True)
    rev = git('rev-parse', '--verify', 'HEAD^{commit}').decode().strip()
    checksums = []
    for platform in ['linux', 'windows']:
        blob = git('archive', '--format=tar', rev, '--', platform, *COMMON)
        files = {}
        with tarfile.open(fileobj=BytesIO(blob), mode='r:') as archive:
            for f in archive:
                if f.isdir() or f.name in OMIT:
                    continue
                p = Path(f.name)
                if (not f.isfile() or p.is_absolute() or '..' in p.parts or
                        any(part in {'.local', 'models', 'runtime', 'build', 'logs'} for part in p.parts[:2])
                        or p.suffix.lower() in BLOCKED):
                    raise ValueError('Unexpected release file: ' + f.name)
                files[f.name] = archive.extractfile(f).read()
        for name in (*COMMON[:-1], platform + '/README.md'):
            if name not in files:
                raise ValueError('Missing ' + name)
        if platform == 'linux':
            # The Windows lock is deliberately outside this platform archive.
            files['THIRD_PARTY.md'] = files['THIRD_PARTY.md'].replace(
                b'](windows/tools/oneapi-lock.json)',
                f'](https://github.com/fenfeida/Arclume/blob/{rev}/windows/tools/oneapi-lock.json)'.encode())
        files['SOURCE_COMMIT'] = (rev + '\n').encode()
        files['README.md'] = (
            f'# Arclume · {platform.title()} · S842\n\n'
            f'双 Intel Arc A770 16 GB · Qwen4-35B-A3B INT4 · TP2\n\n'
            f'1. [准备环境、构建与启动 / Build and run]({platform}/README.md)\n'
            f'2. [部署清单、参数与验证 / Agent deployment guide](DEPLOY.md)\n'
            f'3. [完整源码、网页与实测 / Full project](https://github.com/fenfeida/Arclume/tree/{rev})\n\n'
            'This archive contains source for one platform. No weights, web console or gateway.\n'
        ).encode()
        path = destination / f'Arclume-{platform}-source.zip'
        with zipfile.ZipFile(path, 'w') as out:
            for name, data in sorted(files.items()):
                entry = zipfile.ZipInfo('Arclume/' + name, (1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = (0o100755 if name.endswith('.sh') else 0o100644) << 16
                out.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checksums.append(f'{digest}  {path.name}\n')
        print(path.name, len(files), digest)
    (destination/'SHA256SUMS').write_text(''.join(checksums), encoding='ascii', newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'dist')
    package(parser.parse_args().out)
