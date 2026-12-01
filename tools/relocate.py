#!/usr/bin/env python3
"""Point the as-run scripts of this repository at your own directories.

Written for the artifact release; it is not part of any measured pipeline.

The scripts under experiments/*/src and third_party/ ran with absolute paths. For the release those paths were renamed
to placeholders:

    /encore/runs/<run name>   one working directory per experiment run
    /encore/base              shared base directory (model cache, Python environments, upstream checkouts, data)
    /encore/scratch           scratch space of the image workloads
    /encore/archive           archive disk (MIRACL, moved run directories)
    /encore/shared            job registry shared between runs
    /encore/remote            working folder on the second machine (two Tiptoe runs)

Some scripts also join the base directory with runs/<run name>: on our server /encore/base/runs and /encore/runs were
the same directory, so a new layout needs ROOT/base/runs to lead to ROOT/runs (--stage makes that link).

usage:
    python tools/relocate.py --root /data/encore --out /data/encore/src_copy
    python tools/relocate.py --root /data/encore --out /data/encore/src_copy --only quality_three_seeds \\
        --update-manifests --stage
    python tools/relocate.py --root /data/encore --out /tmp/x --gpu-map GPU-4ed2b07d-...=GPU-<yours>

What it does. It prints every adaptation, manifest change, staged file and GPU replacement, and the number of files
whose paths it rewrote (with --verbose, each of those files):
  1. copies experiments/<name>/src (all experiments, or --only) to OUT/<name>/ and third_party/ to OUT/third_party/,
     with /encore/ replaced by ROOT/ in every text file;
  2. adapts the copies where an as-run script calls a file that the repository does not have (see ADAPTATIONS);
  3. --update-manifests: rewrites the sha256 values of every source_manifest.json in the copies to the hashes of the
     copies. The manifests in the repository keep the as-run values; the released files differ from them by the
     renamed paths and the recorded text fixes (PROVENANCE.tsv), and the copies differ again by ROOT, so the
     self-checks that read these manifests (quality_source/common.py, dev_test_selection/*/common.py) would stop;
  4. --stage: creates under ROOT what the quality scripts read from fixed places and the repository holds: the bench
     package (ROOT/base/encbench/bench/, from experiments/quality_three_seeds/src/encbench/), the release markers
     (ROOT/runs/campaign_0915/{client,cost}/, from experiments/quality_three_seeds/results/inputs/release_markers/), and
     the link ROOT/base/runs -> ROOT/runs (a symbolic link: Linux, like the pipeline itself). Existing files are left
     alone; a differing one stops the tool;
  5. --gpu-map OLD=NEW (repeatable): replaces a GPU UUID in the copies. Several scripts select or assert a GPU by
     UUID; the tool lists the UUIDs that remain in the copies.

The repository itself is never modified. Result files are not copied.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = {".py", ".sh", ".rs", ".go", ".cpp", ".h", ".hpp", ".json", ".toml", ".yaml", ".yml", ".txt", ".md", ".cfg",
        ".diff"}
GPU = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

# (experiment, file under src/, exact as-run line, replacement, why)
ADAPTATIONS = [
    ("quality_three_seeds", "three_seeds/a2_finish.sh",
     'taskset -c 62,63,126,127 "$PY" src/record_tables.py > logs/a2/record_tables.log 2>&1 || exit 28',
     'echo "record_tables.py is not part of the release; step skipped" > logs/a2/record_tables.log',
     "the as-run step 9 calls src/record_tables.py, an internal summary script that is not in the repository; "
     "without this change the script stops there (exit 28) before finalize.py"),
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rewrite(data, suffix, root):
    """The bytes of a copied file: /encore/ replaced by ROOT/ in text files."""
    if suffix.lower() not in TEXT:
        return data, False
    text = data.decode("utf-8")
    if "/encore/" not in text:
        return data, False
    return text.replace("/encore/", root + "/").encode("utf-8"), True


def copy_tree(src, dest, root, verbose):
    done = changed = 0
    for f in sorted(src.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        target = dest / f.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        data, hit = rewrite(f.read_bytes(), f.suffix, root)
        target.write_bytes(data)
        done += 1
        changed += hit
        if hit and verbose:
            print(f"paths    {target}")
    return done, changed


def adapt(out, names):
    for exp, rel, old, new, why in ADAPTATIONS:
        if exp not in names:
            continue
        f = out / exp / rel
        text = f.read_text(encoding="utf-8")
        assert text.count(old) == 1, (f, "the as-run line was not found once")
        f.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
        print(f"adapted  {f}: {why}")


def update_manifests(out):
    for m in sorted(out.rglob("source_manifest.json")):
        value = json.loads(m.read_text(encoding="utf-8"))
        if not isinstance(value.get("sha256"), dict):
            continue
        for name, digest in value["sha256"].items():
            f = m.parent / name
            if not f.is_file():
                print(f"manifest {m}: {name} is listed but not in the copy; left as {digest[:12]}...")
                continue
            now = sha256(f)
            if now != digest:
                value["sha256"][name] = now
                print(f"manifest {m}: {name} {digest[:12]}... -> {now[:12]}...")
        m.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def place(src, target, root):
    data, _ = rewrite(src.read_bytes(), src.suffix, root)
    if target.exists():
        if target.read_bytes() != data:
            raise SystemExit(f"{target} exists and differs from {src}; remove it or stage by hand")
        print(f"present  {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    print(f"staged   {target}  (from {src.relative_to(ROOT).as_posix()})")


def stage(root):
    r = Path(root)
    quality = ROOT / "experiments" / "quality_three_seeds"
    bench = quality / "src" / "encbench" / "bench"
    for f in sorted(bench.glob("*.py")):
        place(f, r / "base" / "encbench" / "bench" / f.name, root)
    markers = quality / "results" / "inputs" / "release_markers" / "campaign_0915"
    for f in sorted(markers.rglob("*.json")):
        place(f, r / "runs" / "campaign_0915" / f.relative_to(markers), root)
    link = r / "base" / "runs"
    (r / "runs").mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        same = link.resolve() == (r / "runs").resolve()
        print(f"present  {link} ({'leads to' if same else 'does NOT lead to'} {r / 'runs'})")
    else:
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(r / "runs", link, target_is_directory=True)
        print(f"linked   {link} -> {r / 'runs'}")


def map_gpus(out, pairs):
    for pair in pairs:
        old, new = pair.split("=", 1)
        for f in sorted(out.rglob("*")):
            if f.is_file() and f.suffix.lower() in TEXT:
                text = f.read_text(encoding="utf-8")
                if old in text:
                    f.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
                    print(f"gpu      {f}: {old} -> {new} ({text.count(old)}x)")


def list_gpus(out):
    seen = {}
    for f in sorted(out.rglob("*")):
        if f.is_file() and f.suffix.lower() in TEXT:
            for u in set(GPU.findall(f.read_text(encoding="utf-8"))):
                seen.setdefault(u, []).append(f)
    if seen:
        print(f"\nGPU UUIDs in the copies (scripts select or assert these devices; map them with --gpu-map):")
        for u, files in sorted(seen.items(), key=lambda kv: -len(kv[1])):
            print(f"   {u}  {len(files)} files, e.g. {files[0]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="directory that replaces /encore")
    ap.add_argument("--out", required=True, help="where the rewritten copies are written")
    ap.add_argument("--only", nargs="*", help="experiment names; default: all")
    ap.add_argument("--update-manifests", action="store_true", help="rewrite source_manifest.json hashes in the copies")
    ap.add_argument("--stage", action="store_true", help="place the bench package, the release markers and the runs link under ROOT")
    ap.add_argument("--gpu-map", nargs="*", default=[], metavar="OLD=NEW", help="replace GPU UUIDs in the copies")
    ap.add_argument("--verbose", action="store_true", help="list every copy whose paths were rewritten")
    args = ap.parse_args()
    root = args.root.rstrip("/")
    out = Path(args.out)
    names = []
    done = changed = 0
    for exp in sorted((ROOT / "experiments").iterdir()):
        if not (exp / "src").is_dir() or (args.only and exp.name not in args.only):
            continue
        names.append(exp.name)
        d, c = copy_tree(exp / "src", out / exp.name, root, args.verbose)
        done, changed = done + d, changed + c
    d, c = copy_tree(ROOT / "third_party", out / "third_party", root, args.verbose)
    done, changed = done + d, changed + c
    print(f"{done} files written to {out}, {changed} of them with rewritten paths (/encore -> {root})")
    adapt(out, names)
    if args.update_manifests:
        update_manifests(out)
    if args.gpu_map:
        map_gpus(out, args.gpu_map)
    if args.stage:
        stage(root)
    list_gpus(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
