"""Compile inspire_actor_pre.rs with the exact rustc command and rlibs of the step5 probe build
(which is the published actor build with the source path swapped)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

R = Path('/encore/runs/baseline_x3_0927/courier')
STEP5 = Path('/encore/runs/parallel_setup_0925/step5/build/BUILD.json')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = R / 'build'
    out.mkdir(parents=True, exist_ok=False)
    build = json.loads(STEP5.read_text())
    cmd = list(build['command'])
    src_i = cmd.index('/encore/runs/parallel_setup_0925/src/inspire_actor_probe.rs')
    cmd[src_i] = str(R / 'src' / 'inspire_actor_pre.rs')
    out_i = cmd.index('-o') + 1
    cmd[out_i] = str(out / 'inspire_actor_pre')
    for lib, digest in build['dependencies'].items():
        assert sha(lib) == digest, lib
    with (out / 'compile.log').open('x') as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800, cwd=str(out))
    print((out / 'compile.log').read_text()[-4000:])
    assert r.returncode == 0, 'compile failed'
    (out / 'BUILD.json').write_text(json.dumps(dict(command=cmd, dependencies=build['dependencies'],
        source_sha256=sha(R / 'src' / 'inspire_actor_pre.rs'), binary_sha256=sha(out / 'inspire_actor_pre'),
        derived_from=str(STEP5)), indent=2))
    print('built', sha(out / 'inspire_actor_pre'))


if __name__ == '__main__':
    main()
