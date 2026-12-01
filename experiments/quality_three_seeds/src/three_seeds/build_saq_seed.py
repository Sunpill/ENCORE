"""Build a copy of saq_aligned whose only change is that the srand seed comes from COURIER_SAQ_SEED.

The published binary calls std::srand(20260915) once in main; saqlib's random rotation
(utils/rotator.hpp: FloatRowMat::Random -> std::rand) is the only consumer. Default seed unchanged.
Compile command = protocol_aligned/build.json's command with the source and output paths replaced.
usage: build_saq_seed.py OUTDIR
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

CAMPAIGN = Path('/encore/runs/campaign_0915')
HERE = CAMPAIGN / 'quality/protocol_aligned'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
build = json.loads((HERE / 'build.json').read_text())
source = (HERE / 'saq_aligned.cpp').read_text()
assert sha(HERE / 'saq_aligned.cpp') == build['source_hashes'][str(HERE / 'saq_aligned.cpp')]
for path, digest in build['source_hashes'].items():
    assert sha(path) == digest, path
before = '    std::srand(20260915);\n'
after = ('    unsigned courier_seed = 20260915;\n'
         '    if (const char* text = std::getenv("COURIER_SAQ_SEED")) courier_seed = static_cast<unsigned>(std::stoul(text));\n'
         '    std::cerr << "saq_srand_seed " << courier_seed << \'\\n\';\n'
         '    std::srand(courier_seed);\n')
assert source.count(before) == 1
(out / 'saq_aligned_seed.cpp').write_text(source.replace(before, after))
command = [str(out / 'saq_aligned_seed.cpp') if a == str(HERE / 'saq_aligned.cpp') else
           str(out / 'saq_aligned_seed') if a == str(HERE / 'saq_aligned') else a for a in build['command']]
assert command != build['command']
deps = CAMPAIGN / 'codec_deps/usr'
subprocess.run(command, env=dict(os.environ, LD_LIBRARY_PATH=str(deps / 'lib/x86_64-linux-gnu')), check=True)
record = dict(command=command, published_command=build['command'], binary_sha256=sha(out / 'saq_aligned_seed'),
              published_binary_sha256=build['binary_sha256'], source_sha256=sha(out / 'saq_aligned_seed.cpp'),
              published_source_sha256=sha(HERE / 'saq_aligned.cpp'), replaced=before, replacement=after,
              compiler=subprocess.run(['g++', '--version'], capture_output=True, text=True).stdout.splitlines()[0])
(out / 'BUILD.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=1))
