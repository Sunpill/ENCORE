"""Copies of the released encoder and preparation scripts with only these changes, each asserted to apply once:
encoder: any dataset name; free-space guard 60 -> 8 GiB (the driver gates disk itself).
preparation: any dataset name; k-means seed argument (default the released 1234); --tiptoe-only skips the PACMANN
PCA and fvecs, which seeds 2 and 3 do not use. usage: patch_sources.py OLD_BASELINES OUT_DIR"""
import sys
from pathlib import Path

old, out = Path(sys.argv[1]), Path(sys.argv[2])


def patch(src, dst, edits):
    s = src.read_text()
    for a, b in edits:
        assert s.count(a) == 1, (dst, a)
        s = s.replace(a, b)
    dst.write_text(s)


patch(old / "source_v3/encode_tasb.py", out / "encode_tasb_beir.py", [
    ("p.add_argument('--dataset', choices=['nq', 'msmarco'], required=True)", "p.add_argument('--dataset', required=True)"),
    ("free > (60 << 30) +", "free > (8 << 30) +"),
])
patch(old / "source_v13/prepare_ann_inputs.py", out / "prepare_seeded.py", [
    ("p.add_argument('--dataset', choices=['nq', 'msmarco'], required=True)", "p.add_argument('--dataset', required=True)"),
    ("p.add_argument('--clusters', type=int, default=1280)\n",
     "p.add_argument('--clusters', type=int, default=1280)\n    p.add_argument('--seed', type=int, default=1234)\n"
     "    p.add_argument('--tiptoe-only', action='store_true')\n"),
    ("seed=1234, verbose", "seed=args.seed, verbose"),
    ("    pc_float, mean_float = pca_components(x, rounded=False)\n"
     "    np.savez(out/'pacmann_pca.npz', components=pc_float, mean=mean_float)\n"
     "    fvecs(out/'pacmann_documents.fvecs', x, pc_float, mean_float)\n"
     "    fvecs(out/'pacmann_queries.fvecs', q, pc_float, mean_float)\n",
     "    if not args.tiptoe_only:\n"
     "        pc_float, mean_float = pca_components(x, rounded=False)\n"
     "        np.savez(out/'pacmann_pca.npz', components=pc_float, mean=mean_float)\n"
     "        fvecs(out/'pacmann_documents.fvecs', x, pc_float, mean_float)\n"
     "        fvecs(out/'pacmann_queries.fvecs', q, pc_float, mean_float)\n"),
    ("manifest = dict(dataset=", "manifest = dict(kmeans_seed=args.seed, tiptoe_only=args.tiptoe_only, dataset="),
])
print("patched")
