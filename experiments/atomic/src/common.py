"""Paths and helpers of the AToMiC text-to-image run: corpus = AToMiC-Images-v0.2 (Wikipedia images), queries = the 74
TREC 2023 image-suggestion topics with NIST graded judgments (0/1/2). Mirrors the Wiki6M image-query pipeline
(imgquery_infoseek_1103/src) with the roles of text and image swapped.
ATOMIC_DIR selects the run directory; ATOMIC_DRY=1 restricts the corpus to the first two shards."""
import glob, hashlib, json, os, re
from pathlib import Path
import numpy as np

D = Path(os.environ.get("ATOMIC_DIR", "/encore/scratch/atomic_run"))
DRY = os.environ.get("ATOMIC_DRY") == "1"
DATA = Path("/encore/scratch/atomic")
SHARDS = sorted(glob.glob(str(DATA / "images/data/*.parquet")))[:2 if DRY else None]
CORPUS, QSETS, BUILDS = D / "corpus", D / "qsets", D / "builds"
QSET = "test"
SEEDS = (1, 2, 3)
GRID = [1, 4, 16, 32, 64, 100, 128, 256, 512]
SNAP = "/encore/base/hf_cache/hub/models--jinaai--jina-clip-v2/snapshots/e10d47f5691d0454a0fb5d13f46f2199b74cb436"
ROW_STRIDE = 1_000_000          # global row = shard index * ROW_STRIDE + row in shard


def parts():
    names = sorted(glob.glob(str(D / "emb/emb_*_*.npy")))
    return [re.search(r"emb_(\d+)_(\d+)\.npy", n).groups() for n in names]


def load_x16_all():
    """All embedding parts in (worker, shard) order, fp16, with their global rows and image ids."""
    embs, rows, ids = [], [], []
    for k, p in parts():
        embs.append(np.load(D / f"emb/emb_{k}_{p}.npy"))
        rows.append(np.load(D / f"emb/rows_{k}_{p}.npy"))
        ids += json.loads((D / f"emb/ids_{k}_{p}.json").read_text())
    return np.concatenate(embs), np.concatenate(rows), ids


def load_x():
    """Normalized float32 corpus embeddings in corpus order (shard order, first occurrence of each image id)."""
    x16, _, _ = load_x16_all()
    keep = np.load(CORPUS / "keep.npy")
    x = x16[keep].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def nq():
    return len(json.loads((QSETS / QSET / "query_ids.json").read_text()))


def query_text(o):
    return ". ".join(v.strip() for v in (o["page_title"], o["section_title"], o["context_section_description"]) if v and v.strip())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def image_files(ids, out):
    """Write the WebP bytes of the given image ids to out/<id>.webp (for the reranker), reading only the shards that hold them."""
    import pyarrow.parquet as pq
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    need = {i for i in ids if not (out / f"{i}.webp").exists()}
    if not need:
        return 0
    rows, all_ids = np.load(CORPUS / "rows_kept.npy"), json.loads((CORPUS / "doc_ids.json").read_text())
    where = {}
    for gid, r in zip(all_ids, rows.tolist()):
        if gid in need:
            where.setdefault(r // ROW_STRIDE, []).append((r % ROW_STRIDE, gid))
    for shard, items in where.items():
        t = pq.read_table(SHARDS[shard], columns=["image_id", "image"])
        col_id, col_im = t.column("image_id"), t.column("image")
        for r, gid in items:
            assert col_id[r].as_py() == gid
            (out / f"{gid}.webp").write_bytes(col_im[r].as_py()["bytes"])
    return len(need)
