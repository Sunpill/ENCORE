import gzip, json, sys, time
import numpy as np, torch
from transformers import AutoModel
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLForConditionalGeneration
from common import D, GZ, record
from score_img import RERANKER

forward = Qwen2VLForConditionalGeneration.forward
def drop(self, *a, **kw):
    kw.pop("mm_token_type_ids", None)
    return forward(self, *a, **kw)
Qwen2VLForConditionalGeneration.forward = drop

m = AutoModel.from_pretrained(RERANKER, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="eager").to("cuda").eval()
img = sys.argv[1]
texts = []
with gzip.open(GZ, "rt", encoding="utf-8") as f:
    for line in f:
        o = json.loads(line)
        if o["wikipedia_title"] in ("Golf", "Spaghetti") or len(texts) < 14:
            texts.append(record(o))
        if len(texts) >= 16 and any(t.startswith("Golf ") for t in texts):
            break
with torch.no_grad():
    m.compute_score([[img, texts[0]]], query_type="image", doc_type="text")
    torch.cuda.synchronize(); t = time.time()
    v = m.compute_score([[img, t] for t in texts], query_type="image", doc_type="text", batch_size=16)
    torch.cuda.synchronize()
print("pairs/s", round(len(texts) / (time.time() - t), 2), "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 1))
for t, s in sorted(zip(texts, np.asarray(v).tolist()), key=lambda z: -z[1])[:5]:
    print(round(s, 4), t[:60].replace("\n", " "))
