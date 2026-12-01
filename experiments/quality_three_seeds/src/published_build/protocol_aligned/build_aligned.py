import json
import os
from pathlib import Path
import subprocess

from common import CAMPAIGN, HERE, require_release, save, sha

require_release()
original = CAMPAIGN / 'vendor/SAQ/saqlib/quantization/caq/caq_encoder.hpp'
overlay_root = CAMPAIGN / 'codec/saq_onebit_fix/include'
overlay = overlay_root / 'quantization/caq/caq_encoder.hpp'
before = 'if (num_bits_ > 1) {\n            if (centroid)'
after = 'if (num_bits_ > 0) {\n            if (centroid)'
source = original.read_text()
assert source.count(before) == 1
assert overlay.read_text() == source.replace(before, after)
prior = json.loads((CAMPAIGN / 'codec/saq_onebit_fix/validation.json').read_text())
assert prior['gate'] == 'passed' and prior['unchanged_record_bits'] == [0, 2, 3]
dependencies = CAMPAIGN / 'codec_deps/usr'
environment = dict(os.environ, LD_LIBRARY_PATH=str(dependencies / 'lib/x86_64-linux-gnu'))
command = ['g++', '-std=c++20', '-O3', '-march=native', '-ffp-contract=off', '-fopenmp',
           '-I' + str(overlay_root), '-I' + str(CAMPAIGN / 'vendor/SAQ/saqlib'),
           '-I' + str(dependencies / 'include'), '-I' + str(dependencies / 'include/eigen3'),
           str(HERE / 'saq_aligned.cpp'), '-o', str(HERE / 'saq_aligned'),
           '-L' + str(dependencies / 'lib/x86_64-linux-gnu'), '-lfmt', '-lglog', '-lgflags', '-lunwind']
subprocess.run(command, env=environment, check=True)
files = [original, overlay, HERE / 'saq_aligned.cpp', CAMPAIGN / 'codec/saq_onebit_fix/validation.json']
files.extend(sorted((CAMPAIGN / 'vendor/SAQ/saqlib').rglob('*.hpp')))
save(HERE / 'build.json', dict(command=command, binary_sha256=sha(HERE / 'saq_aligned'),
                             source_hashes={str(p): sha(p) for p in files},
                             implementation='official_source_plus_onebit_code_transfer_fix',
                             source_commit='2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52',
                             original_source_unchanged=True, packed_loader_is_new_adapter=True))
print('Official SAQ adapter compiled with verified existing one-bit overlay', flush=True)
