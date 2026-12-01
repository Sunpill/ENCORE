"""C1 for dense encoders: exact cosine/IP retrieval over the full corpus."""
import numpy as np


def exact_search(emb_chunks_iter, all_ids, chunk_docs, Q, qids, k, log, device="cuda:0"):
    """Q: (nq, d) fp32 normalized. Streams fp16 emb chunks through the GPU."""
    import torch
    Qt = torch.from_numpy(Q.astype(np.float32)).to(device)
    nq = Q.shape[0]
    top_s = torch.full((nq, k), -1e30, device=device)
    top_i = torch.full((nq, k), -1, dtype=torch.long, device=device)
    for c, emb in emb_chunks_iter:
        base = c * chunk_docs
        E = torch.from_numpy(emb).to(device).float()
        scores = Qt @ E.T
        idx = torch.arange(base, base + E.shape[0], device=device)[None, :].expand(nq, -1)
        cat_s = torch.cat([top_s, scores], dim=1)
        cat_i = torch.cat([top_i, idx], dim=1)
        top_s, sel = torch.topk(cat_s, k, dim=1)
        top_i = torch.gather(cat_i, 1, sel)
        if c % 20 == 0:
            log.info(f"dense search chunk {c}")
    results = {}
    ts, ti = top_s.cpu().numpy(), top_i.cpu().numpy()
    for i, qid in enumerate(qids):
        results[qid] = {all_ids[int(d)]: float(s) for s, d in zip(ts[i], ti[i]) if d >= 0}
    return results
