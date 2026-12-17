"""Portable paths, configuration and checkpoint serialization."""
import hashlib
import json
import os
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(os.environ.get('CALLM_PMO_CACHE', Path.home() / '.cache/callm_pmo')).expanduser().resolve()
BUNDLE = json.loads((ROOT / 'config.json').read_text())
CONFIG = BUNDLE['optimization']
REGISTRY = BUNDLE['tasks']
TASKS = list(REGISTRY)
MODEL_METADATA = json.loads((ROOT / 'data/model.json').read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(value, stream, protocol=4)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def version():
    paths = sorted((ROOT / 'callm').glob('*.py')) + [ROOT / 'config.json'] + [Path(os.environ['CALLM_TASK_DIR']) / 'run.py', Path(os.environ['CALLM_TASK_DIR']) / 'config.json']
    return digest({str(path.relative_to(ROOT)): sha(path) for path in paths})


def check_model(path):
    path = Path(path)
    for name, expected in MODEL_METADATA['files'].items():
        if sha(path / name) != expected:
            raise RuntimeError('Model or tokenizer hash mismatch: ' + name)
