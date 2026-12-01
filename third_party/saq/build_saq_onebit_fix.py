import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path('/encore/runs/campaign_0915')
OUT = ROOT / 'codec/saq_onebit_fix'
OUT.mkdir(exist_ok=True)
header = Path('quantization/caq/caq_encoder.hpp')
original = ROOT / 'vendor/SAQ/saqlib' / header
text = original.read_text()
before = 'if (num_bits_ > 1) {\n            if (centroid)'
after = 'if (num_bits_ > 0) {\n            if (centroid)'
assert text.count(before) == 1
patched = text.replace(before, after)
overlay = OUT / 'include' / header
overlay.parent.mkdir(parents=True, exist_ok=True)
overlay.write_text(patched)
(OUT / 'patch.diff').write_text(''.join(difflib.unified_diff(text.splitlines(True), patched.splitlines(True), fromfile=str(original), tofile=str(overlay))))
deps = ROOT / 'codec_deps/usr'
env = os.environ.copy()
env['LD_LIBRARY_PATH'] = str(deps / 'lib/x86_64-linux-gnu')
common = ['g++', '-std=c++20', '-O3', '-march=native', '-ffp-contract=off',
          '-I' + str(ROOT / 'vendor/SAQ/saqlib'), '-I' + str(deps / 'include'),
          '-I' + str(deps / 'include/eigen3')]
links = ['-L' + str(deps / 'lib/x86_64-linux-gnu'), '-lfmt', '-lglog', '-lgflags', '-lunwind']
records = []
for kind in ('original', 'fixed'):
    include = ['-I' + str(OUT / 'include')] if kind == 'fixed' else []
    binary = OUT / ('gate_' + kind)
    command = common[:1] + include + common[1:] + [str(ROOT / 'saq_onebit_gate.cpp'), '-o', str(binary)] + links
    subprocess.run(command, env=env, check=True)
    for bits in (0, 1, 2, 3):
        output = OUT / f'{kind}_b{bits}.records.bin'
        run = subprocess.run([str(binary), str(bits), str(output)], env=env, capture_output=True, text=True)
        record = dict(kind=kind, bits=bits, exit_code=run.returncode, stdout=run.stdout, stderr=run.stderr)
        records.append(record)
        print(json.dumps(record), flush=True)
        assert run.returncode == (3 if kind == 'original' and bits == 1 else 0)
for bits in (0, 2, 3):
    assert (OUT / f'original_b{bits}.records.bin').read_bytes() == (OUT / f'fixed_b{bits}.records.bin').read_bytes()
probe = (ROOT / 'saq_probe.cpp').read_text()
probe = probe.replace('    SAQuantizerSingle quantizer(parameters.get());', '    for (const auto& part : parameters->quant_plan) std::cerr << "plan " << part.first << " " << part.second << "\\n";\n    SAQuantizerSingle quantizer(parameters.get());')
probe = probe.replace('<< "\\\"N\\\":" << n', '<< "\\\"implementation_variant\\\":\\\"official_source_plus_onebit_code_transfer_fix\\\",\\\"N\\\":" << n')
assert 'implementation_variant' in probe
source = OUT / 'saq_probe_onebit_fix.cpp'
source.write_text(probe)
command = common[:1] + ['-I' + str(OUT / 'include')] + common[1:] + [str(source), '-o', str(OUT / 'saq_probe_onebit_fix')] + links
subprocess.run(command, env=env, check=True)
result = dict(gate='passed', original_sha256=hashlib.sha256(text.encode()).hexdigest(),
              fixed_sha256=hashlib.sha256(patched.encode()).hexdigest(), tests=records,
              unchanged_record_bits=[0, 2, 3], build_command=command,
              scope='Separate header overlay; official source and failed NQ run preserved. No pruning guarantees tested.')
(OUT / 'validation.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
