import json, collections, sys
import numpy as np

raw = sys.argv[1]
v = {}
for l in open(f"{raw}/infoseek_val.jsonl"):
    x = json.loads(l); v[x["data_id"]] = x
k = {}
for l in open(f"{raw}/infoseek_val_withkb.jsonl"):
    x = json.loads(l); k[x["data_id"]] = x

img2ent = collections.defaultdict(set)
img2text = {}
for i, x in v.items():
    img2ent[x["image_id"]].add(k[i]["entity_id"])
    img2text[(x["image_id"], k[i]["entity_id"])] = k[i]["entity_text"]

# one relevant article per query image; images whose questions point to several entities are dropped
cand = sorted(im for im, s in img2ent.items() if len(s) == 1)
perm = np.random.default_rng(20261103).permutation(len(cand))
order = [cand[j] for j in perm]

with open(f"{raw}/query_order.tsv", "w") as f:
    for im in order:
        e = next(iter(img2ent[im]))
        f.write(f"{im}\t{e}\t{img2text[(im, e)]}\n")
with open(f"{raw}/extract_list.txt", "w") as f:
    for im in order[:1200]:
        f.write(f"{im}.JPEG\n")
print(len(img2ent), "images,", len(cand), "single-entity,", "wrote order + first 1200 to extract")
