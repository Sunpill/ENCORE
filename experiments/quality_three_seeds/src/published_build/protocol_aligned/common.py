import hashlib
import json
from pathlib import Path

ROOT = Path('/encore/base')
CAMPAIGN = ROOT / 'runs/campaign_0915'
HERE = Path(__file__).resolve().parent
QUALITY = CAMPAIGN / 'quality'
ENVIRONMENTS = ROOT / 'micromamba/envs'
RELEASE = CAMPAIGN / 'client/TIMING_RELEASE.json'
MAXSIM_RELEASE = CAMPAIGN / 'client/MAXSIM_TIMING_RELEASE.json'
POLICIES = ('raw', 'strict_cap1.5')
R_VALUES = (32, 64, 128, 256)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def timing_released(path=RELEASE):
    if not path.exists():
        return False
    value = json.loads(path.read_text(encoding='utf-8'))
    return value.get('released') is True and value.get('status') == 'complete'


def require_release():
    if not timing_released(RELEASE) or not timing_released(MAXSIM_RELEASE):
        raise SystemExit('Cost/client/MaxSim timing is not fully released; no compute is allowed')


def text_prefix(text):
    return text.encode('utf-8')[:2048].decode('utf-8', errors='ignore')


def source_identity():
    frozen = json.loads((HERE / 'source_manifest.json').read_text())
    for name, digest in frozen['new_files_sha256'].items():
        assert sha(HERE / name) == digest, name
    return {'source_manifest_sha256': sha(HERE / 'source_manifest.json'),
            'plan_sha256': sha(HERE / 'PLAN.json'),
            'source_inputs_sha256': sha(HERE / 'source_inputs.json')}


def bind_identity(directory, identity):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / 'run_identity.json'
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise RuntimeError(f'Run identity changed; use a new run directory: {directory}')
    else:
        patterns = ('*.done.json', 'complete.json', 'COMPLETE.json', '*.sqlite', '*.packed.bin')
        if any(next(directory.rglob(pattern), None) is not None for pattern in patterns):
            raise RuntimeError(f'Existing artifacts have no frozen run identity: {directory}')
        save(marker, identity)


def dataset_inputs(dataset):
    expected = json.loads((HERE / 'source_inputs.json').read_text())[dataset]
    source = QUALITY / dataset
    actual = {}
    for name, digest in expected['pinned_files'].items():
        actual[name] = sha(source / name)
        assert actual[name] == digest, name
    for name in expected['first_snapshot_files']:
        actual[name] = sha(source / name)
    return {'files_sha256': actual,
            'first_snapshot_files': expected['first_snapshot_files'],
            'first_snapshot_meaning': 'No historical hash available locally; frozen before this run reads these inputs, not historical identity proof'}
