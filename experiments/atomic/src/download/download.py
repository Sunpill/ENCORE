import sys, time
from huggingface_hub import snapshot_download
D = "/encore/scratch/atomic"
for repo, sub in (("TREC-AToMiC/TREC-2023-Text-to-Image", "topics"), ("TREC-AToMiC/atomic2023-small_text2image", "nist2023"),
                  ("TREC-AToMiC/AToMiC-Images-v0.2", "images")):
    t0 = time.time()
    snapshot_download(repo, repo_type="dataset", local_dir=f"{D}/{sub}", max_workers=8)
    print(repo, "done", round(time.time() - t0), "s", flush=True)
print("ALL_DONE", flush=True)
