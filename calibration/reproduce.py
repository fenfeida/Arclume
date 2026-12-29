"""Verify the baked-in ranker or repeat the CPU fit from the separate U72 feature file."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent/'windows/src/src/b-line/src/kernels/drafter/dflash.cpp'


def coefficients():
    values = json.loads((HERE/'policy.json').read_bytes())
    if len(values) != 6 or any(len(r) != 32 for r in values):
        raise ValueError('Expected two policies with three depths and 32 coefficients each')
    return [v for row in values for v in row]


def verify():
    text = KERNEL.read_text(encoding='utf8').split('constexpr float local_policy[6][32]={')[1].split('};')[0]
    gpu = [float(k[:-1]) for k in re.findall(r'[-+0-9.]+[eE][+-]\d+f', text)]
    if struct.pack('<192f', *gpu) != struct.pack('<192f', *coefficients()):
        raise ValueError('The Windows kernel does not match policy.json')
    print('192/192 binary32 coefficients match the Windows kernel')


def repeat(program, features):
    info = json.loads((HERE/'features.json').read_bytes())
    with features.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != info['sha256']:
            raise ValueError('Unexpected feature archive digest')
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'u72.bin'
        with gzip.open(features, 'rb') as f, path.open('xb') as dest:
            shutil.copyfileobj(f, dest)
        if path.stat().st_size != 36668 * (3 + 17*32*8):
            raise ValueError('Unexpected matrix size')
        fitted = json.loads(subprocess.check_output([str(program.resolve()), str(path)]))
    if len(fitted) != 6 or any(len(row) != 32 for row in fitted):
        raise ValueError('Invalid coefficient table')
    errors = [abs(x-y) for x, y in zip(coefficients(), sum(fitted, []), strict=True)]
    if not all(math.isfinite(e) and e <= 1e-6 for e in errors):
        raise ValueError('Fit does not match the historical policy')
    print(f'192 fitted coefficients within 1e-6, maximum absolute error {max(errors):.3g}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path)
    p.add_argument('--features', type=Path)
    args = p.parse_args()
    if bool(args.fit) != bool(args.features):
        p.error('Supply both --fit and --features or neither')
    verify()
    if args.fit:
        repeat(args.fit, args.features)
