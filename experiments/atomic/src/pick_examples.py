"""Figure examples, all after the same jina-reranker-m0 rerank of each system's top 32 (COURIER p=128): queries where
COURIER's top 1 is NIST-relevant and the top 1 of PILLAR, PACMANN and Tiptoe is not, in at least one run of every system
("consistency" counts the runs out of 12 where it holds). Each system is shown in its first run where it holds (seed 1
when it does). Each system's own top 1 (no reranker) is recorded too. Writes OUT/candidates.json and OUT/sheets/<qid>.jpg.
usage: pick_examples.py OUT name=rankings.txt ..."""
import json, sys, textwrap
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from common import CORPUS, DATA, ROW_STRIDE, SEEDS, SHARDS, save
from score_atomic import CE_DIR, cached, courier, ranking_arms

P = 128
THEIRS = ["pillar_c3", "pacmann192", "tiptoe"]
LABEL = dict(courier="COURIER (ours)", pillar_c3="PILLAR", pacmann192="PACMANN", tiptoe="Tiptoe")
FONT, BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
TILE, GAP = 320, 16


def image_urls(ids):
    rows, all_ids = np.load(CORPUS / "rows_kept.npy"), json.loads((CORPUS / "doc_ids.json").read_text())
    where = {}
    for gid, r in zip(all_ids, rows.tolist()):
        if gid in ids:
            where.setdefault(r // ROW_STRIDE, set()).add(gid)
    urls = {}
    for shard, need in where.items():
        t = pq.read_table(SHARDS[shard], columns=["image_id", "image_url"]).to_pydict()
        urls |= {i: u for i, u in zip(t["image_id"], t["image_url"]) if i in need}
    return urls


def verdict(g):
    return ("relevant (NIST grade 2)", (0, 120, 0)) if g == 2 else ("relevant (NIST grade 1)", (0, 120, 0)) if g == 1 else \
        ("judged not relevant", (190, 0, 0)) if g == 0 else ("not judged by NIST", (110, 110, 110))


def sheet(c, path):
    big, small, label = ImageFont.truetype(BOLD, 22), ImageFont.truetype(FONT, 15), ImageFont.truetype(BOLD, 17)
    text = textwrap.wrap(c["description"], 150)[:3]
    top = 20 + 34 + 22 * len(text) + 14
    w = 4 * TILE + 5 * GAP
    img = Image.new("RGB", (w, top + TILE + 90), "white")
    dr = ImageDraw.Draw(img)
    dr.text((GAP, 20), f"{c['page_title']}  /  {c['section_title']}", font=big, fill="black")
    for i, line in enumerate(text):
        dr.text((GAP, 20 + 34 + 22 * i), line, font=small, fill=(60, 60, 60))
    for j, sys_ in enumerate(["courier"] + THEIRS):
        x = GAP + j * (TILE + GAP)
        im = Image.open(CE_DIR / "images" / f"{c['top1'][sys_]['id']}.webp").convert("RGB")
        im.thumbnail((TILE, TILE))
        img.paste(im, (x + (TILE - im.width) // 2, top + (TILE - im.height) // 2))
        dr.rectangle((x - 1, top - 1, x + TILE, top + TILE), outline=(200, 200, 200))
        v, col = verdict(c["top1"][sys_]["grade"])
        dr.text((x, top + TILE + 10), LABEL[sys_], font=label, fill="black")
        dr.text((x, top + TILE + 36), v, font=small, fill=col)
        dr.text((x, top + TILE + 58), f"run {c['top1'][sys_]['run']}; holds in {c['top1'][sys_]['holds']}/3 runs", font=small, fill=(110, 110, 110))
    img.save(path, quality=90)


def main():
    out = Path(sys.argv[1])
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    d = courier()
    arms = ranking_arms(sys.argv[2:], d["qids"])
    scores, rels = cached(), d["rels"]
    topics = {t["id"]: t for t in map(json.loads, open(DATA / "nist2023/query.jsonl", encoding="utf-8"))}
    lists = {("courier", s): d["saq"][s][P] for s in SEEDS} | {("courier64", s): d["saq"][s][64] for s in SEEDS}
    for name, l in arms.items():
        base, s = name.rsplit("_s", 1)
        lists[(base, int(s))] = l

    def rerank(q, lst):
        return sorted(lst[:32], key=lambda doc: (-scores[f"{q}|{doc}"], doc))

    def rel(q, doc):
        return (rels[q].get(doc) or 0) > 0

    cands = []
    for q in d["qids"]:
        ce1 = {k: rerank(q, l[q])[0] for k, l in lists.items()}
        own1 = {k: l[q][0] for k, l in lists.items()}
        ok = {("courier", s): rel(q, ce1[("courier", s)]) for s in SEEDS} | {(b, s): not rel(q, ce1[(b, s)]) for b in THEIRS for s in SEEDS}
        hold = {b: sum(ok[(b, s)] for s in SEEDS) for b in ["courier"] + THEIRS}
        if min(hold.values()) < 1:
            continue
        run = {b: next(s for s in SEEDS if ok[(b, s)]) for b in hold}
        t = topics[q]
        c = dict(qid=q, page_title=t["page_title"], section_title=t["section_title"], description=t["context_section_description"],
                 positives=sum(g > 0 for g in rels[q].values()), grade2=sum(g == 2 for g in rels[q].values()),
                 top1={b: dict(run=run[b], holds=hold[b], id=ce1[(b, run[b])], grade=rels[q].get(ce1[(b, run[b])]),
                               ce=scores[f"{q}|{ce1[(b, run[b])]}"], own_id=own1[(b, run[b])], own_grade=rels[q].get(own1[(b, run[b])]))
                       for b in ["courier"] + THEIRS},
                 positives_in_top32={b: float(np.mean([sum(rel(q, x) for x in lists[(b, s)][q][:32]) for s in SEEDS]))
                                     for b in ["courier"] + THEIRS},
                 courier_p64_also=all(rel(q, ce1[("courier64", s)]) for s in SEEDS),
                 own_setting_also=all(rel(q, own1[("courier", s)]) for s in SEEDS)
                 and not any(rel(q, own1[(b, s)]) for b in THEIRS for s in SEEDS),
                 theirs_judged_wrong=sum(rels[q].get(ce1[(b, run[b])]) == 0 for b in THEIRS), consistency=sum(hold.values()))
        c["score"] = (c["consistency"] - 8 + 2 * (c["top1"]["courier"]["grade"] == 2) + c["theirs_judged_wrong"] + c["own_setting_also"]
                      + c["courier_p64_also"] + sum(c["positives_in_top32"][b] == 0 for b in THEIRS))
        cands.append(c)
    cands.sort(key=lambda c: -c["score"])
    urls = image_urls({v[k] for c in cands for v in c["top1"].values() for k in ("id", "own_id")})
    for c in cands:
        for v in c["top1"].values():
            v["url"], v["own_url"] = urls.get(v["id"]), urls.get(v["own_id"])
        sheet(c, out / "sheets" / f"{c['qid']}.jpg")
    save(out / "candidates.json", cands)
    print(json.dumps(dict(queries=len(d["qids"]), candidates=len(cands),
                          own_setting_also=sum(c["own_setting_also"] for c in cands),
                          courier_p64_also=sum(c["courier_p64_also"] for c in cands))), flush=True)
    for c in cands:
        print(c["score"], c["consistency"], c["qid"], c["page_title"], "/", c["section_title"], c["top1"]["courier"]["grade"],
              [c["top1"][b]["grade"] for b in THEIRS], c["positives_in_top32"], c["own_setting_also"], flush=True)


if __name__ == "__main__":
    main()
