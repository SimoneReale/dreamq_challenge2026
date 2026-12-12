#!/usr/bin/env python3
"""Check the package's immutable files against SHA256SUMS."""
import hashlib
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
errors = []
lines = (root / 'SHA256SUMS').read_text().splitlines()
for line in lines:
    digest, name = line.split('  ', 1)
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        errors.append(name + ': missing or invalid path')
        continue
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        errors.append(name + ': checksum mismatch')
if errors:
    print('\n'.join(errors), file=sys.stderr)
    sys.exit(1)
print(f'Verified {len(lines)} files')
