"""MIRACL-en copies of the Table IV baseline scripts, each edit asserted to apply exactly once (count given otherwise):
the MIRACL paths and PREPARED.json in place of the BEIR prepared views, the 799 dev queries in place of the fixed 400,
the adaptation's k-means seed argument (as run_seeds.sh added it), shard directories sorted numerically, and two memory
changes that leave every value bit-identical: the encoder shards are memory-mapped before concatenation, and the
k-means input rint(x*s) is built in row blocks instead of as whole-matrix temporaries (about 200 GB less peak RAM).
usage: patch_miracl.py OUT_DIR"""
import sys
from pathlib import Path

R = Path("/encore/runs")
C3 = R / "released_beir5_1103/src"
M = R / "msmarco_baselines_1103/src"
out = Path(sys.argv[1])
P = "Path('/encore/archive/miracl/prepared')"
BASE_OLD = "Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_msmarco/sweep_prepared')"


def patch(src, dst, edits):
    s = src.read_text()
    for e in edits:
        a, b, n = e if len(e) == 3 else (*e, 1)
        assert s.count(a) == n, (dst, a, s.count(a))
        s = s.replace(a, b)
    (out / dst).write_text(s)


patch(C3 / "encode_tasb_beir.py", "encode_tasb_miracl.py", [
    ("data = Path('/encore/base/encbench/data') / args.dataset",
     "data = Path('/encore/archive/miracl/data')"),
    ("prepared = Path('/encore/runs/campaign_0915/quality/protocol_aligned/datasets') / args.dataset / 'prepared'",
     f"prepared = {P}"),
    ("(prepared / 'prepared.done.json')", "(prepared / 'PREPARED.json')"),
    ("['prepared.done.json','query_ids.json'", "['PREPARED.json','query_ids.json'"),
    ("fixed 400 query cohort", "MIRACL-en dev queries"),
])

patch(C3 / "verify_enc.py", "verify_enc_miracl.py", [
    ('assert np.load(shards[0] / "queries.npy").shape == (400, 768)\n'
     'assert json.loads((prep / "query_ids.json").read_text()) == json.loads(\n'
     '    (Path("/encore/runs/campaign_0915/quality/protocol_aligned/datasets") / enc.name / "prepared/query_ids.json").read_text())\n',
     'assert np.load(shards[0] / "queries.npy").shape == (len(json.loads((prep / "query_ids.json").read_text())), 768)\n'),
])

patch(C3 / "prepare_seeded.py", "prepare_seeded_miracl.py", [
    ("shards = sorted(source.glob('shard*'))", "shards = sorted(source.glob('shard*'), key=lambda p: int(p.name[5:]))"),
    ("np.load(s/'documents.npy') for s in shards", "np.load(s/'documents.npy', mmap_mode='r') for s in shards"),
    ("q.shape == (400, 768)", "q.shape == (799, 768)"),
    ("    route_x = np.rint(x*32).astype(np.float32)\n",
     "    route_x = np.empty(x.shape, dtype=np.float32)\n"
     "    for i in range(0, len(x), 1 << 20):\n"
     "        route_x[i:i + (1 << 20)] = np.rint(x[i:i + (1 << 20)]*32)\n"),
    ("query_count=400", "query_count=len(q)"),
])

patch(M / "prep_tiptoe.py", "adapt_prep_tiptoe.py", [
    (f"BASE = {BASE_OLD}", f"BASE = {P}"),
    ("(BASE / 'prepared.done.json')", "(BASE / 'PREPARED.json')"),
    (".reshape(400, 768)", ".reshape(-1, 768)"),
    ("    ap.add_argument('--threads', type=int, default=16)\n",
     "    ap.add_argument('--threads', type=int, default=16)\n    ap.add_argument('--seed', type=int, default=1234)\n"),
    ("seed=1234, verbose", "seed=a.seed, verbose"),
    ("    route = np.rint(np.asarray(x, dtype=np.float32) * a.s0).astype(np.float32)\n",
     "    route = np.empty(x.shape, dtype=np.float32)\n"
     "    for i in range(0, len(x), 1 << 20):\n"
     "        route[i:i + (1 << 20)] = np.rint(x[i:i + (1 << 20)] * a.s0)\n"),
    ("(fresh_msmarco sweep_prepared, full orthogonal rotation)", "(MIRACL-en prepared, full orthogonal rotation)"),
])

patch(M / "prep_pacmann192.py", "adapt_prep_pacmann192.py", [
    (f"BASE = {BASE_OLD}", f"BASE = {P}"),
    ("(BASE / 'prepared.done.json')", "(BASE / 'PREPARED.json')"),
    (".reshape(400, 768)", ".reshape(-1, 768)"),
])

patch(M / "score_x3.py", "score_x3_miracl.py", [
    (f"PREP = {BASE_OLD}", f"PREP = {P}"),
    ("data.iter_docs(\"msmarco\")", "data.iter_docs(\"miracl\")"),
    ("                mrr_at10=next((1 / (i + 1) for i, v in enumerate(grades) if v > 0), 0.))\n",
     "                mrr_at10=next((1 / (i + 1) for i, v in enumerate(grades) if v > 0), 0.),\n"
     "                judged_at10=sum(1 for d in ranked[:10] if d in rels) / 10)\n"),
    ("for m in ('ndcg_at10', 'mrr_at10')}", "for m in ('ndcg_at10', 'mrr_at10', 'judged_at10')}", 2),
])
print("patched")
