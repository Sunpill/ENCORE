"""Compile inspire_actor_probe.rs with the exact rustc command and rlibs of the published actor build."""
import hashlib
import json
import subprocess
from pathlib import Path

R = Path('/encore/runs/parallel_setup_0925')
PUB = Path('/encore/runs/followup_0917/client_cost_v2/compile_preflight_v1/BUILD.json')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = R / 'step5' / 'build'
    out.mkdir(parents=True, exist_ok=False)
    build = json.loads(PUB.read_text())
    cmd = list(build['command'])
    src_i = cmd.index('/encore/runs/followup_0917/client_cost_v2/inspire_actor.rs')
    cmd[src_i] = str(R / 'src' / 'inspire_actor_probe.rs')
    out_i = cmd.index('-o') + 1
    cmd[out_i] = str(out / 'inspire_actor_probe')
    for lib, digest in build['dependencies'].items():
        assert sha(lib) == digest, lib
    with (out / 'compile.log').open('x') as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    assert r.returncode == 0, 'compile failed'
    (out / 'BUILD.json').write_text(json.dumps(dict(command=cmd, dependencies=build['dependencies'],
        source_sha256=sha(R / 'src' / 'inspire_actor_probe.rs'), binary_sha256=sha(out / 'inspire_actor_probe'),
        derived_from=str(PUB)), indent=2))
    print('built', sha(out / 'inspire_actor_probe'))


if __name__ == '__main__':
    main()
