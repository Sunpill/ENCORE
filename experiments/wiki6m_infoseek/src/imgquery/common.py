import glob, hashlib, json, os, re
from pathlib import Path
import numpy as np

# IMGQ_DIR points a dry run at a copy of the layout built from the embedding parts present so far
D = Path(os.environ.get("IMGQ_DIR", "/encore/runs/imgquery_infoseek_1103"))
DRY = os.environ.get("IMGQ_DRY") == "1"
CORPUS, QSETS, BUILDS = D / "corpus", D / "qsets", D / "builds"
GZ = D / "raw/Wiki6M_ver_1_0.jsonl.gz"
SEEDS = (1, 2, 3)
GRID = [1, 4, 16, 32, 64, 100, 128, 256, 512]


def parts():
    names = sorted(glob.glob(str(D / "emb/emb_*_*.npy")))
    return [re.search(r"emb_(\d+)_(\d+)\.npy", n).groups() for n in names]


def load_x16_all():
    """All embedding parts in (worker, part) order, fp16, with their Wiki6M line numbers and ids."""
    embs, rows, ids = [], [], []
    for k, p in parts():
        embs.append(np.load(D / f"emb/emb_{k}_{p}.npy"))
        rows.append(np.load(D / f"emb/rows_{k}_{p}.npy"))
        ids += json.loads((D / f"emb/ids_{k}_{p}.json").read_text())
    return np.concatenate(embs), np.concatenate(rows), ids


def load_x():
    """Normalized float32 corpus embeddings in corpus order (Wiki6M line order, first occurrence of each id)."""
    x16, _, _ = load_x16_all()
    keep = np.load(CORPUS / "keep.npy")
    x = x16[keep].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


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


def record(o):
    return (o["wikipedia_title"] + " " + o["wikipedia_content"]).encode("utf-8")[:2048].decode("utf-8", "ignore")
