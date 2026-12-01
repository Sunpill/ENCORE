"""Is the deleted legacy FP16 chunk equal to float16(fresh FP32 chunk)?  sha256 test against the manifest."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

Q = Path('/encore/runs/campaign_0915/quality')
E = Path('/encore/runs/eval_0916/encoder_full_run_1789486361')

for ds in sys.argv[1:]:
    man = json.loads((Q / ds / 'input_manifest.json').read_text())
    enc = json.loads((E / ds / 'COMPLETE.json').read_text())
    assert len(man['chunks']) == len(enc['chunks'])
    for index in (0, len(man['chunks']) // 2, len(man['chunks']) - 1):
        fresh = np.load(enc['chunks'][index]['path'])
        buf = io.BytesIO()
        np.save(buf, fresh.astype(np.float16))
        digest = hashlib.sha256(buf.getvalue()).hexdigest()
        print(ds, index, fresh.shape, 'cast_sha', digest[:16], 'legacy_sha', man['chunks'][index]['sha256'][:16],
              'EQUAL' if digest == man['chunks'][index]['sha256'] else 'DIFFERENT',
              'legacy_exists', Path(man['chunks'][index]['path']).exists(), flush=True)
