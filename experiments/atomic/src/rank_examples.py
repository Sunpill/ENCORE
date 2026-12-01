"""Ranked copies of the chosen example sheets (a '#k' banner with the run consistency) and one PDF of all of them.
usage: rank_examples.py EXAMPLES_DIR qid ...   ->  EXAMPLES_DIR/ranked/{NN_qid.jpg, examples.pdf}"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
root = Path(sys.argv[1])
cands = {c["qid"]: c for c in json.load(open(root / "candidates.json"))}
out = root / "ranked"
out.mkdir(exist_ok=True)
pages = []
for k, q in enumerate(sys.argv[2:], 1):
    sheet = Image.open(root / "sheets" / f"{q}.jpg")
    page = Image.new("RGB", (sheet.width, sheet.height + 44), "white")
    page.paste(sheet, (0, 44))
    ImageDraw.Draw(page).text((16, 12), f"#{k}   outcome holds in {cands[q]['consistency']}/12 runs "
                              f"(COURIER {cands[q]['top1']['courier']['holds']}/3, PILLAR {cands[q]['top1']['pillar_c3']['holds']}/3, "
                              f"PACMANN {cands[q]['top1']['pacmann192']['holds']}/3, Tiptoe {cands[q]['top1']['tiptoe']['holds']}/3)",
                              font=ImageFont.truetype(BOLD, 18), fill=(40, 40, 160))
    page.save(out / f"{k:02d}_{q}.jpg", quality=92)
    pages.append(page)
pages[0].save(out / "examples.pdf", save_all=True, append_images=pages[1:], resolution=110)
print(len(pages), "pages", flush=True)
