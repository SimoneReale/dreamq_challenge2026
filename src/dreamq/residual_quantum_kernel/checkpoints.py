"""Atomic progress markers with content checksums for safe interrupted-run resume."""
from pathlib import Path
import json
import os
import uuid
from dreamq.utils import file_digest, write_json


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    write_json(temporary,value)
    temporary.replace(path)


def atomic_csv(path, frame, compression=None):
    path = Path(path)
    temporary = path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    frame.to_csv(temporary,index=False,compression=compression)
    temporary.replace(path)


def mark_complete(directory, files, **metadata):
    directory = Path(directory)
    atomic_json(directory/'complete.json',{'files':{name:file_digest(directory/name) for name in files},**metadata})


def completed(directory):
    directory = Path(directory)
    path = directory/'complete.json'
    if not path.exists():
        return None
    marker = json.loads(path.read_text())
    for name,expected in marker['files'].items():
        target = directory/name
        if not target.is_file() or file_digest(target) != expected:
            raise ValueError(f'Corrupt/incomplete checkpoint {target}; completion checksum differs')
    return marker
