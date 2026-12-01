import os, sys, time
import numpy as np, torch
from huggingface_hub import snapshot_download
from transformers import AutoModel

REV = "e10d47f5691d0454a0fb5d13f46f2199b74cb436"
path = snapshot_download("jinaai/jina-clip-v2", revision=REV,
                         allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model", "*.py"])
print("snapshot", path)
m = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32).to("cuda").eval()

imgs = sys.argv[1:3]
texts = [l.split("\t")[2].strip() for l in open(sys.argv[3]).readlines()[:2]]
texts += ["A photograph of a kitchen microwave oven.", "Fokker 100 is a regional jet airliner."]
t = time.time()
with torch.no_grad():
    ei = m.encode_image(imgs, truncate_dim=768)
    et = m.encode_text(texts, truncate_dim=768)
print("dims", ei.shape, et.shape, "norms", np.linalg.norm(ei, axis=1), np.linalg.norm(et, axis=1), "sec", round(time.time() - t, 2))
ei = ei / np.linalg.norm(ei, axis=1, keepdims=True); et = et / np.linalg.norm(et, axis=1, keepdims=True)
print("texts", texts)
print(np.round(ei @ et.T, 4))
