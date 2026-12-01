"""Pick 800 InfoSeek val query images (seeded order, image present in the M2KR tar, entity present in Wiki6M),
split dev = first 400 / test = next 400, and embed them with the jina-clip-v2 image tower (bf16, 768, normalized)."""
import json, time
import numpy as np, torch
from transformers import AutoModel
from common import D, DRY, QSETS, parts, save

SNAP = "/encore/base/hf_cache/hub/models--jinaai--jina-clip-v2/snapshots/e10d47f5691d0454a0fb5d13f46f2199b74cb436"


def main():
    have = set()
    for k, p in parts():
        have.update(json.loads((D / f"emb/ids_{k}_{p}.json").read_text()))
    chosen, no_image, no_entity = [], 0, 0
    for line in open(D / "raw/query_order.tsv", encoding="utf-8"):
        im, ent, text = line.rstrip("\n").split("\t")
        if not (D / "images" / f"{im}.JPEG").exists():
            no_image += 1
            continue
        if ent not in have and not DRY:
            no_entity += 1
            continue
        chosen.append((im, ent, text))
        if len(chosen) == 800:
            break
    assert len(chosen) == 800, len(chosen)
    m = AutoModel.from_pretrained(SNAP, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    for name, sel in (("dev", chosen[:400]), ("test", chosen[400:])):
        out = QSETS / name
        out.mkdir(parents=True, exist_ok=True)
        paths = [str(D / "images" / f"{im}.JPEG") for im, _, _ in sel]
        with torch.no_grad():
            q = np.asarray(m.encode_image(paths, truncate_dim=768, batch_size=32), dtype=np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        np.save(out / "queries.npy", q)
        save(out / "query_ids.json", [im for im, _, _ in sel])
        save(out / "query_texts.json", paths)
        save(out / "qrels.json", {im: {ent: 1} for im, ent, _ in sel})
        save(out / "entities.json", {im: text for im, _, text in sel})
    dev_e, test_e = {e for _, e, _ in chosen[:400]}, {e for _, e, _ in chosen[400:]}
    save(QSETS / "QUERIES.json", dict(scanned_until=chosen[-1][0], skipped_no_image=no_image, skipped_no_entity=no_entity,
                                     dev_entities=len(dev_e), test_entities=len(test_e), shared_entities=len(dev_e & test_e),
                                     dtype="bf16", truncate_dim=768, finished=time.time()))
    print("queries done", no_image, no_entity, len(dev_e), len(test_e), len(dev_e & test_e), flush=True)


if __name__ == "__main__":
    main()
