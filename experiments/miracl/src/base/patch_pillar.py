"""MIRACL-en copies of our PILLAR re-implementation (pillar_cmp_1104/src): every script unchanged except
pl_common.py, whose query, DenseOn and clustered-order roots point at MIRACL views (run_pillar.sh builds them), each edit
asserted to apply once. usage: patch_pillar.py OUT_DIR"""
import shutil
import sys
from pathlib import Path

src = Path("/encore/runs/pillar_cmp_1104/src")
out = Path(sys.argv[1])
for name in ("pl_index.py", "pl_minilm.py", "pl_pca192.py", "pl_run.py", "pl_score.py"):
    shutil.copy(src / name, out / name)
s = (src / "pl_common.py").read_text()
V = "Path('/encore/archive/miracl/base/pillar/views')"
for a, b in [("QUALITY = RUNS / 'campaign_0915/quality'", f"QUALITY = {V} / 'quality'"),
             ("CAMPAIGN = RUNS / 'eval_0916/quality_campaign_1789487160'", f"CAMPAIGN = {V} / 'campaign'"),
             ("SEEDS = RUNS / 'quality_seeds_0930'", f"SEEDS = {V} / 'seeds'")]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
(out / "pl_common.py").write_text(s)
print("patched")
