#!/usr/bin/env python3
"""Recompute every number of the paper from the raw result files in this repository and compare.

Written for the artifact release; it is not part of any measured pipeline.
Needs Python 3.9+ and nothing outside the standard library. Runs in one to two minutes.

usage:
  python tools/check_paper_numbers.py                 check every table and every in-text number
  python tools/check_paper_numbers.py --only table_quality table_swap_cost
  python tools/check_paper_numbers.py --list          list what is covered
  python tools/check_paper_numbers.py --verbose       print every compared value
  python tools/check_paper_numbers.py --write-claims  also rewrite CLAIMS_TEXT.md and CLAIMS.md

Tables. Each module tools/tables/<name>.py describes one table of the paper:
  PAPER      file name under paper/tables/ (the table as printed in the manuscript)
  TABULAR    index of the tabular inside that file (default 0)
  expected(root) -> list of (row_label, values)
             row_label  cleaned first cell of the row in the paper; "label#2" selects the second row with that
                        label; an int selects the row by position
             values     one entry per remaining cell: a number, a string, a list of numbers (for cells printed as
                        "a / b / c"), or None for a cell that holds no result
  TOL        optional {(row_label, column): tolerance} for cells that match only within a stated tolerance
  KNOWN      optional {(row_label, column): reason} for cells that are known to differ, with the reason

In-text numbers. Each module tools/claims/<name>.py has
  claims(root) -> list of dicts with keys
             id, where (section of the paper), text (the sentence fragment), printed (numbers as printed),
             computed (numbers recomputed from raw files), kind (one of KINDS below), source (files),
             tol (optional), note (optional), known (optional: the reason why the printed and the recomputed values
             differ; such a value is reported as a known difference instead of a mismatch), cross_check (optional:
             the id of the claim whose numbers this one recomputes a second way; it is checked, not counted again)
  NOT_REPRODUCED  optional list of dicts (id, where, text, printed, reason): numbers of the paper that no file of
             this repository supports; they are listed and counted, not compared

What the summary counts. A value is one number of a table cell (a cell printed as "a / b / c" holds three) or one
number or word that a claim prints. Every compared value falls in one class:
  exact        the recomputed value, rounded to the decimals the paper prints, is the printed value
  convention   the raw files give the printed value only through a rounding convention of the paper: a difference
               or ratio of printed (rounded) values, a truncation, a double rounding, rounding up or to a round
               number, or an exact tie at the last printed digit. Every such value must be listed, with its
               unrounded value and the rule, in tools/conventions.json; one that is not listed is an error (an
               entry marked note_only lists, for information, a value that is exact under standard rounding)
  recorded     a value of a claim of kind "recorded": it matches, but only a script comment or a record supports it
  known        the printed value and the raw files disagree; the module states why
  mismatch     anything else
The tool exits with status 0 only if there is no mismatch, no table cell with digits that no module covers, no
claim of an unknown kind, and no missing or stale entry in tools/conventions.json.

How a rounding convention is found. After its normal evaluation every module is evaluated a second time with the
helpers through which it rounds a value to its printed digits replaced by the identity (function `unrounded`): r2
and p2 in tools/tables/_quality_raw.py, tools/claims/baselines_text.py and tools/claims/crossmodal_lateinteraction.py,
round in tools/tables/table_download.py, and the truncation math.floor in tools/claims/quality.py. A value whose
unrounded result does not round to the printed value depends on the convention. A value that matches only within
a module's tolerance, or only as an exact tie, depends on a convention too.
"""
import argparse
import builtins
import datetime
import importlib.util
import io
import json
import math
import platform
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import _tex  # noqa: E402

KINDS = {
    "measured": "read from a raw output file of a run",
    "derived": "arithmetic over measured values (the formula is in the module)",
    "modelled": "computed by a cost model or a projection, not observed in a run",
    "assumed": "an extrapolation that rests on an assumption the note states",
    "configured": "a constant set in the code or in the plan of the runs",
    "recorded": "stated only in a script comment or a record; no raw output supports it",
    "cited": "taken from another paper or from third-party code, not measured here",
}
COMPARED = ("exact", "convention", "recorded", "known", "mismatch")

# Paper tables that hold no measured result.
NO_RESULTS = {"tab_previous.tex": "Table 1 compares protocols described in the literature."}

# Cells with digits that are labels, not results: {table file: [(row index, column index), ...]}.
# Filled in by the table modules' authors; every entry is explained in the module of that table.
NOT_RESULT_CELLS = {}

CONVENTIONS = ROOT / "tools" / "conventions.json"


READS = set()
_OPEN, _IOOPEN = builtins.open, io.open


def _recording_open(file, *a, **k):
    try:
        f = Path(file).resolve()
        if ROOT in f.parents and f.relative_to(ROOT).parts[0] not in ("tools", "paper"):
            READS.add(f.relative_to(ROOT).as_posix())
    except (TypeError, ValueError, OSError):
        pass
    return _OPEN(file, *a, **k)


def record_reads(on):
    builtins.open = io.open = _recording_open if on else _OPEN


def in_tools(mod):
    """True for a module loaded from tools/tables, tools/claims or tools/figures."""
    f = getattr(mod, "__file__", None) or ""
    return bool(f) and Path(f).resolve().parent.parent == ROOT / "tools"


def fresh_helpers():
    """Forget the helper modules imported for an earlier module, so that each module's file reads are seen and the
    unrounded evaluation of one module never reaches the next."""
    for name, mod in list(sys.modules.items()):
        if in_tools(mod):
            del sys.modules[name]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def identity(x, *args):
    return x


def unrounded(mod):
    """Replace, in a loaded module and in the helper modules it imported, every helper that rounds a value to the
    digits the paper prints by the identity."""
    for m in [mod] + [m for m in list(sys.modules.values()) if in_tools(m)]:
        for name in ("r2", "p2"):
            if callable(getattr(m, name, None)):
                setattr(m, name, identity)
        stem = Path(m.__file__).stem
        if stem == "table_download":          # round(x, 2) of the two Table 8 cells printed as differences
            m.round = identity
        if stem == "quality":                 # the truncation behind the conclusion's "at least 99.1%"
            m.math = types.SimpleNamespace(**{k: getattr(math, k) for k in dir(math) if not k.startswith("_")})
            m.math.floor = identity


def rounded(x, nd):
    return float(f"{x:.{nd}f}")


def match(printed, value, tol=0):
    """How the recomputed value gives the printed text: "exact", "tie" (the value is an exact tie at the last
    printed digit, which may print either way), "tol" (only within the module's stated tolerance), or None."""
    p = _tex.number(printed)
    if p is None:
        return None
    nd = _tex.decimals(printed)
    if rounded(value, nd) == rounded(p, nd):
        return "exact"
    if abs(p - value) <= 0.5 * 10 ** (-nd) + 1e-9:
        return "tie"
    if tol and abs(p - value) <= tol + 1e-12:
        return "tol"
    return None


def classify(how, unrounded_matches, known):
    if how is None:
        return "known" if known else "mismatch"
    return "exact" if how == "exact" and unrounded_matches else "convention"


def find_row(rows, label):
    if isinstance(label, int):
        return label
    want, nth = label, 1
    if "#" in label and label.rsplit("#", 1)[1].isdigit():
        want, nth = label.rsplit("#", 1)[0], int(label.rsplit("#", 1)[1])
    seen = 0
    for i, r in enumerate(rows):
        if r and r[0] == want:
            seen += 1
            if seen == nth:
                return i
    return None


def evaluate(mod, function):
    """The module's results, then the same results with its rounding helpers replaced by the identity."""
    normal = getattr(mod, function)(ROOT)
    unrounded(mod)
    return normal, getattr(mod, function)(ROOT)


def value_record(**kw):
    record = dict(cross=None, reason="", how=None, value=None, unrounded=None, kind="table")
    record.update(kw)
    return record


def check_table(mod, stem, verbose):
    rows = _tex.rows(ROOT / "paper" / "tables" / mod.PAPER, getattr(mod, "TABULAR", 0))
    tol = getattr(mod, "TOL", {})
    known = getattr(mod, "KNOWN", {})
    normal, second = evaluate(mod, "expected")
    assert [r[0] for r in normal] == [r[0] for r in second], f"{stem}: the unrounded evaluation changed the rows"
    values, problems, covered = [], [], set()

    def add(label, j, part, printed, value, how, again, unrounded_value, reason):
        cls = classify(how, again, reason)
        tail = f"row {label!r}, col {j}" + ("" if part is None else f", part {part + 1}")
        values.append(value_record(module=stem, key=("table", stem, label, j, part), id=str(label), printed=printed,
                                   value=value, unrounded=unrounded_value, cls=cls, how=how, reason=reason,
                                   place=f"{mod.PAPER} {tail}"))
        if cls == "known":
            problems.append(f"known difference at {tail}: paper {printed}, raw {value!r}. {reason}")
        elif cls == "mismatch":
            problems.append(f"MISMATCH at {tail}: paper {printed}, raw {value!r}")
        if verbose:
            print(f"      {cls:10s} {str(label):28.28s} col {j:2d}{'' if part is None else '.' + str(part + 1)}  "
                  f"paper {printed}  raw {value!r}  unrounded {unrounded_value!r}")

    for (label, cells), (_, cells2) in zip(normal, second):
        i = find_row(rows, label)
        if i is None:
            problems.append(f"MISMATCH: row not found in the paper: {label!r}")
            values.append(value_record(module=stem, key=("table", stem, label, 0, None), id=str(label),
                                       printed="<row>", cls="mismatch", place=f"{mod.PAPER} row {label!r}"))
            continue
        row = rows[i]
        for j, (v, u) in enumerate(zip(cells, cells2), 1):
            if v is None:
                continue
            cell = row[j] if j < len(row) else "<missing>"
            covered.add((i, j))
            reason = known.get((label, j), "")
            t = tol.get((label, j), 0)
            if isinstance(v, (list, tuple)):
                parts = [x.strip() for x in cell.split("/")]
                if len(parts) != len(v):
                    add(label, j, None, cell, list(v), None, False, u, reason)
                    continue
                for k, (p, x, y) in enumerate(zip(parts, v, u)):
                    add(label, j, k, p, x, match(p, float(x), t), match(p, float(y)) == "exact", y, reason)
            elif isinstance(v, str):
                if not any(ch.isdigit() for ch in cell) and _tex.clean(v) == cell:
                    continue                      # a heading of the table: compared, but not a result
                add(label, j, None, cell, v, "exact" if _tex.clean(v) == cell else None, _tex.clean(u) == cell, u, reason)
            else:
                add(label, j, None, cell, v, match(cell, float(v), t), match(cell, float(u)) == "exact", u, reason)
    numeric = {(i, j) for i, r in enumerate(rows) for j, c in enumerate(r) if j > 0 and any(ch.isdigit() for ch in c)}
    uncovered = sorted(numeric - covered)
    return values, problems, numeric, covered, uncovered, rows


def status_of(values, cross=None):
    classes = {v["cls"] for v in values}
    if "mismatch" in classes:
        status = "MISMATCH"
    elif "known" in classes:
        status = "KNOWN DIFFERENCE"
    elif classes == {"cited"}:
        status = "cited"
    elif "recorded" in classes:
        status = "matches a record only"
    elif "convention" in classes:
        status = "ok, rounding convention"
    else:
        status = "ok"
    return f"cross-check of {cross}: {status}" if cross else status


def check_claims(mod, stem, verbose):
    normal, second = evaluate(mod, "claims")
    assert [c["id"] for c in normal] == [c["id"] for c in second], f"{stem}: the unrounded evaluation changed the claims"
    values, problems, lines = [], [], []
    for c, d in zip(normal, second):
        kind = c.get("kind", "derived")
        printed, computed, again = c["printed"], c["computed"], d["computed"]
        if not isinstance(printed, (list, tuple)):
            printed, computed, again = [printed], [computed], [again]
        mine = []

        def add(k, p, x, y, cls, how):
            mine.append(value_record(module=stem, key=("claim", stem, c["id"], k), id=c["id"], printed=str(p), value=x,
                                     unrounded=y, cls=cls, how=how, kind=kind, cross=c.get("cross_check"),
                                     reason=c.get("known", ""),
                                     place=f"{c['where']}, {c['id']}" + (f", value {k + 1}" if len(printed) > 1 else "")))

        if kind not in KINDS:
            problems.append(f"MISMATCH {c['id']}: unknown kind {kind!r}")
            add(0, printed[0], None, None, "mismatch", None)
        elif kind == "cited":
            for k, p in enumerate(printed):
                add(k, p, None, None, "cited", None)
        elif not isinstance(computed, (list, tuple)) or len(printed) != len(computed):
            problems.append(f"MISMATCH {c['id']}: printed {printed}, recomputed {computed}")
            add(0, printed[0], computed, again, "mismatch", None)
        else:
            for k, (p, x, y) in enumerate(zip(printed, computed, again)):
                if isinstance(p, str) and _tex.number(p) is None:
                    how, ok = ("exact" if str(x) == p else None), str(y) == p
                else:
                    how, ok = match(str(p), float(x), c.get("tol", 0)), match(str(p), float(y)) == "exact"
                cls = classify(how, ok, c.get("known"))
                add(k, p, x, y, "recorded" if kind == "recorded" and cls in ("exact", "convention") else cls, how)
            classes = {v["cls"] for v in mine}
            if "mismatch" in classes:
                problems.append(f"MISMATCH {c['id']}: printed {printed}, recomputed {computed}")
            elif "known" in classes:
                problems.append(f"known difference {c['id']}: printed {printed}, recomputed {computed}. {c['known']}")
        values += mine
        status = status_of(mine, c.get("cross_check"))
        lines.append((c["id"], c["where"], c["text"], c["printed"], c["computed"], kind, c.get("source", ""), status,
                      c.get("note", "")))
        if verbose:
            print(f"      {status:36.36s} {c['id']:34.34s} printed {c['printed']}  recomputed {c['computed']}")
    for n in getattr(mod, "NOT_REPRODUCED", []):
        printed = n["printed"] if isinstance(n["printed"], (list, tuple)) else [n["printed"]]
        for k, p in enumerate(printed):
            values.append(value_record(module=stem, key=("claim", stem, n["id"], k), id=n["id"], printed=str(p),
                                       cls="not reproduced", kind="-", reason=n["reason"], text=n["text"],
                                       place=f"{n['where']}, {n['id']}"))
        lines.append((n["id"], n["where"], n["text"], n["printed"], None, "-", "", "NOT REPRODUCED", n["reason"]))
    return values, problems, lines


def load_conventions():
    entries = {}
    for e in json.loads(CONVENTIONS.read_text(encoding="utf-8"))["entries"]:
        if "claim" in e:
            key = ("claim", e["module"], e["claim"], e["index"])
        else:
            key = ("table", e["module"], e["row"], e["column"], e.get("part"))
        assert key not in entries, f"two entries for {key} in tools/conventions.json"
        entries[key] = e
    return entries


def apply_conventions(values, entries, modules_run):
    """Attach its entry of tools/conventions.json to every value of the class "convention", and to the exact values
    that an entry marked note_only lists for information; return the problems."""
    problems, used = [], set()
    for v in values:
        e = entries.get(v["key"])
        if v["cls"] != "convention" and not (e and e.get("note_only") and v["cls"] == "exact"):
            continue
        if e is None:
            problems.append(f"UNDOCUMENTED CONVENTION at {v['place']}: printed {v['printed']}, recomputed {v['value']!r}, "
                            f"unrounded {v['unrounded']!r} (match: {v['how']}); tools/conventions.json has no entry")
            continue
        used.add(v["key"])
        v["entry"] = e
        if e["printed"] != v["printed"]:
            problems.append(f"CONVENTION ENTRY at {v['place']}: tools/conventions.json gives printed {e['printed']!r}, "
                            f"the paper prints {v['printed']!r}")
        if rounded(float(v["unrounded"]), _tex.decimals(e["unrounded"])) != float(e["unrounded"]):
            problems.append(f"CONVENTION ENTRY at {v['place']}: tools/conventions.json gives unrounded {e['unrounded']}, "
                            f"recomputed {v['unrounded']!r}")
    for key, e in entries.items():
        if key[1] in modules_run and key not in used:
            problems.append(f"STALE CONVENTION ENTRY {key}: that value no longer depends on a rounding convention")
    return problems


def header():
    commit = (ROOT / "paper" / "MANUSCRIPT_COMMIT.txt").read_text(encoding="utf-8").strip()
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return ["ENCORE: the numbers of the paper recomputed from the raw files of this repository",
            f"  run          {now}",
            f"  python       {platform.python_implementation()} {platform.python_version()}, {platform.system()} {platform.machine()}",
            f"  manuscript   commit {commit} (paper/MANUSCRIPT_COMMIT.txt; paper/tables/*.tex are its tables)",
            ""]


def count(values, cls, table=None):
    return sum(1 for v in values if v["cls"] == cls and (table is None or (v["kind"] == "table") == table))


def show(x):
    if isinstance(x, float):
        return f"{x:.6f}".rstrip("0").rstrip(".") if 1e-3 <= abs(x) < 1e7 else f"{x:.6g}"
    return repr(x)


def groups(values, cls):
    """Values of one class grouped by their statement (claim id) or table cell, in order."""
    out = {}
    for v in values:
        if v["cls"] == cls:
            out.setdefault((v["module"], v["id"] if v["key"][0] == "claim" else v["key"][2:4]), []).append(v)
    return list(out.values())


def print_sections(values, problems):
    print("ROUNDING CONVENTIONS (the raw files give these printed values only through the rule named; "
          "tools/conventions.json)")
    notes = [v for v in values if v["cls"] == "exact" and v.get("entry")]
    for v in [v for v in values if v["cls"] == "convention"] + notes:
        if v is (notes[0] if notes else None):
            print("  listed for information (standard rounding of the unrounded value gives the printed value):")
        e = v.get("entry", {})
        nd = _tex.decimals(v["printed"])
        plain = "halfway between two printed values" if v["how"] == "tie" else f"which rounds to {float(v['unrounded']):.{nd}f}"
        print(f"  {e.get('where', v['place'])}{'  [cross-check]' if v['cross'] else ''}")
        print(f"      printed {v['printed']}; unrounded {e.get('unrounded', show(v['unrounded']))}, {plain}; "
              f"{e.get('rule', 'NOT LISTED')}" + (f": {e['detail']}" if e.get("detail") else ""))
    print("KNOWN DIFFERENCES (the printed value and the raw files disagree; the reason is the module's)")
    for g in groups(values, "known"):
        v = g[0]
        print(f"  {v['place'].rsplit(', value', 1)[0]}: printed {', '.join(w['printed'] for w in g)}; "
              f"recomputed {', '.join(show(w['value']) for w in g)}")
        print(f"      {v['reason']}")
    print("RECORDED ONLY (the printed value matches a script comment or a record; no raw output supports it)")
    for g in groups(values, "recorded"):
        print(f"  {g[0]['place'].rsplit(', value', 1)[0]}: {', '.join(w['printed'] for w in g)}")
    print("NOT REPRODUCED (stated in the paper; no file of this repository supports the number)")
    for g in groups(values, "not reproduced"):
        v = g[0]
        print(f"  {v['place']}: \"{v['text']}\" (printed {', '.join(w['printed'] for w in g)})")
        print(f"      {v['reason']}")
    print("CITED (taken from other work; not measured here)")
    for g in groups(values, "cited"):
        print(f"  {g[0]['place'].rsplit(', value', 1)[0]}: {', '.join(w['printed'] for w in g)}")
    print("CROSS-CHECKS (second derivations of numbers counted above; checked, not counted again)")
    seen = {}
    for v in values:
        if v["cross"]:
            seen.setdefault((v["module"], v["id"]), []).append(v)
    for (module, cid), g in seen.items():
        print(f"  {module} {cid} recomputes {g[0]['cross']}: {status_of(g)}, {len(g)} values")
    if problems:
        print("PROBLEMS")
        for msg in problems:
            print("  " + msg)


def print_summary(values, uncovered_total, convention_problems, other_problems, full_run):
    counted = [v for v in values if not v["cross"]]
    cross = [v for v in values if v["cross"]]

    def by_kind(cls):
        text = [v for v in counted if v["cls"] == cls and v["kind"] != "table"]
        return len(text), ", ".join(f"{k} {n}" for k in KINDS if (n := sum(v["kind"] == k for v in text)))

    compared = [v for v in counted if v["cls"] in COMPARED]
    n_exact, k_exact = by_kind("exact")
    n_conv, k_conv = by_kind("convention")
    failures = count(values, "mismatch") + uncovered_total + len(convention_problems) + len(other_problems)
    print()
    print("SUMMARY")
    print(f"  values compared                                  {len(compared):5d}  "
          f"({sum(v['kind'] == 'table' for v in compared)} in tables, {sum(v['kind'] != 'table' for v in compared)} in the text)")
    print(f"    exact reproductions                            {count(counted, 'exact'):5d}  "
          f"(tables {count(counted, 'exact', True)}; text {n_exact}: {k_exact})")
    print(f"    reproductions that rely on a rounding rule     {count(counted, 'convention'):5d}  "
          f"(tables {count(counted, 'convention', True)}; text {n_conv}: {k_conv}); listed with their unrounded values")
    print(f"    matched only to a script comment or record     {count(counted, 'recorded'):5d}  (kind recorded; no raw output)")
    print(f"    known differences                              {count(counted, 'known'):5d}")
    print(f"    mismatches                                     {count(counted, 'mismatch'):5d}")
    print(f"  numbers not reproduced (no file supports them)   {count(counted, 'not reproduced'):5d}")
    print(f"  cited numbers                                    {count(counted, 'cited'):5d}")
    print(f"  cross-check values, not counted above            {len(cross):5d}  ({count(cross, 'exact')} exact, "
          f"{count(cross, 'convention')} by a rounding rule, {count(cross, 'known')} known, {count(cross, 'mismatch')} mismatched)")
    if full_run:
        print(f"  table cells with digits not covered by a module  {uncovered_total:5d}")
    print(f"  problems with tools/conventions.json             {len(convention_problems):5d}")
    print(f"  exit status {1 if failures else 0}: " + ("no unexplained mismatch" if not failures else "see PROBLEMS above"))
    return 1 if failures else 0


def write_claims_text(all_lines, values):
    out = ["# Numbers in the running text", "",
           "Generated by `python tools/check_paper_numbers.py --write-claims`. One row per statement of the paper that",
           "gives a number (or a quantified word) outside its tables. Kind of evidence:"]
    out += [f"*{k}*: {v}{'.' if k == list(KINDS)[-1] else ';'}" for k, v in KINDS.items()]
    out += ["Status: *ok*; *ok, rounding convention* (the printed value follows from the raw files only through the rule",
            "listed for it in `tools/conventions.json`; all such values are in the last section); *matches a record only*",
            "(kind recorded: no raw output supports the value); *KNOWN DIFFERENCE* (the module states the reason); *NOT",
            "REPRODUCED* (no file of the repository supports the number); *cross-check of <id>* (a second derivation of",
            "the numbers of claim <id>, not counted again). `python tools/check_paper_numbers.py` prints the counts.", ""]
    for stem, lines in all_lines:
        out += [f"## {stem}", "", "| id | where | statement | printed | recomputed | kind | status | source |",
                "|---|---|---|---|---|---|---|---|"]
        for cid, where, text, printed, computed, kind, source, status, note in lines:
            src = source if isinstance(source, str) else "<br>".join(source)
            more = f" ({note})" if note else ""
            out.append(f"| {cid} | {where} | {text}{more} | {printed} | {computed} | {kind} | {status} | {src} |")
        out.append("")
    out += ["## Rounding conventions", "",
            "Every value of the tables and of the text that the raw files give only through a rounding convention of",
            "the paper, with its unrounded value (recomputed by the checker and listed in `tools/conventions.json`).", "",
            "| where | printed | unrounded | rule | detail |", "|---|---|---|---|---|"]
    for v in values:
        if v["cls"] in ("convention", "exact") and "entry" in v:
            e = v["entry"]
            tag = " (cross-check)" if v["cross"] else " (for information: exact under standard rounding)" if v["cls"] == "exact" else ""
            out.append(f"| {e['where']}{tag} | {v['printed']} | {e['unrounded']} | {e['rule']} | {e.get('detail', '')} |")
    out.append("")
    (ROOT / "CLAIMS_TEXT.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("wrote CLAIMS_TEXT.md")


def write_claims_tables(reads_of):
    index = {}
    for line in (ROOT / "paper" / "TABLE_INDEX.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        m = re.match(r"`([^`]+\.tex)`", cells[1]) if len(cells) >= 3 else None
        if m:
            index[m.group(1)] = cells[0]
    out = ["# Where every table of the paper comes from", "",
           "Generated by `python tools/check_paper_numbers.py --write-claims`. For each table of the paper: the module",
           "that recomputes it and the raw files that module reads (recorded while it ran). Numbers stated only in the",
           "running text are in `CLAIMS_TEXT.md`.", ""]
    def order(f):
        no = index.get(f.name, "")
        return (0, int(no), "") if no.isdigit() else (1, int(no[1:]), "") if no[1:].isdigit() else (2, 0, f.name)

    for tex in sorted((ROOT / "paper" / "tables").glob("*.tex"), key=order):
        no = index.get(tex.name, "")
        out.append(f"## Table {no}: `paper/tables/{tex.name}`" if no else f"## `paper/tables/{tex.name}`")
        out.append("")
        if tex.name in NO_RESULTS:
            out += [NO_RESULTS[tex.name], ""]
            continue
        mods = [m for m in sorted(reads_of) if (ROOT / "tools" / "tables" / (m + ".py")).is_file()
                and load(ROOT / "tools" / "tables" / (m + ".py")).PAPER == tex.name]
        if not mods:
            out += ["No module.", ""]
            continue
        for m in mods:
            out.append(f"- module `tools/tables/{m}.py` reads:")
            out += [f"  - `{f}`" for f in reads_of[m]] or ["  - (no file)"]
        out.append("")
    (ROOT / "CLAIMS.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("wrote CLAIMS.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, help="module names (file names without .py)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--write-claims", action="store_true", help="rewrite CLAIMS_TEXT.md and CLAIMS.md from the modules")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")

    tables = sorted(p for p in (ROOT / "tools" / "tables").glob("*.py") if not p.name.startswith("_"))
    claims = sorted(p for p in (ROOT / "tools" / "claims").glob("*.py") if not p.name.startswith("_"))
    if args.only is not None:
        tables = [p for p in tables if p.stem in args.only]
        claims = [p for p in claims if p.stem in args.only]
    if args.list:
        for p in tables:
            print("table ", p.stem, "->", load(p).PAPER)
        for p in claims:
            print("claims", p.stem)
        return 0

    print("\n".join(header()))
    values, other_problems = [], []
    per_paper, reads_of = {}, {}
    print("TABLES")
    for p in tables:
        fresh_helpers()
        READS.clear()
        record_reads(True)
        try:
            mod = load(p)
            vals, problems, numeric, covered, uncovered, rows = check_table(mod, p.stem, args.verbose)
        finally:
            record_reads(False)
        reads_of[p.stem] = sorted(READS)
        entry = per_paper.setdefault(mod.PAPER, {"modules": [], "numeric": numeric, "covered": set(), "rows": rows})
        entry["modules"].append(p.stem)
        entry["covered"] |= covered
        values += vals
        bad = count(vals, "mismatch")
        extra = f", {len(uncovered)} cells with digits not covered by this module" if uncovered else ""
        print(f"  {'ok ' if not bad else 'BAD'} {p.stem:32s} {len(vals):4d} values: {count(vals, 'exact')} exact, "
              f"{count(vals, 'convention')} by a rounding rule, {count(vals, 'known')} known, {bad} mismatched{extra}")
        for msg in problems:
            print("        " + msg)
        if uncovered and args.verbose:
            for i, j in uncovered[:40]:
                print(f"        not covered: row {i} ({rows[i][0]!r}) col {j}: {rows[i][j]!r}")
    uncovered_total = 0
    if args.only is None:
        print("COVERAGE PER PAPER TABLE (all modules of a table together)")
        for tex in sorted((ROOT / "paper" / "tables").glob("*.tex")):
            if tex.name in NO_RESULTS:
                print(f"  --  {tex.name:34s} no measurement: {NO_RESULTS[tex.name]}")
                continue
            e = per_paper.get(tex.name)
            if e is None:
                print(f"  BAD {tex.name:34s} no module recomputes this table")
                other_problems.append(f"no module recomputes {tex.name}")
                continue
            missing = sorted(e["numeric"] - e["covered"] - set(NOT_RESULT_CELLS.get(tex.name, ())))
            mods = ", ".join(e["modules"])
            if missing:
                print(f"  BAD {tex.name:34s} {len(missing)} cells with digits not covered by any module ({mods})")
                for i, j in missing[:12]:
                    print(f"        row {i} ({e['rows'][i][0]!r}) col {j}: {e['rows'][i][j]!r}")
                uncovered_total += len(missing)
            else:
                print(f"  ok  {tex.name:34s} every cell with digits covered ({mods})")

    all_lines = []
    if claims:
        print("NUMBERS IN THE TEXT")
    for p in claims:
        fresh_helpers()
        READS.clear()
        record_reads(True)
        try:
            mod = load(p)
            vals, problems, lines = check_claims(mod, p.stem, args.verbose)
        finally:
            record_reads(False)
        reads_of[p.stem] = sorted(READS)
        values += vals
        own = [v for v in vals if not v["cross"]]
        statements = len({v["id"] for v in own if v["cls"] != "not reproduced"})
        print(f"  {'ok ' if not count(vals, 'mismatch') else 'BAD'} {p.stem:32s} {statements:3d} statements, "
              f"{sum(v['cls'] in COMPARED for v in own)} values: {count(own, 'exact')} exact, "
              f"{count(own, 'convention')} by a rounding rule, {count(own, 'recorded')} recorded only, "
              f"{count(own, 'known')} known, {count(own, 'mismatch')} mismatched; "
              f"{count(own, 'cited')} cited; {count(own, 'not reproduced')} not reproduced; "
              f"{sum(1 for v in vals if v['cross'])} cross-check values")
        for msg in problems:
            print("        " + msg)
        all_lines.append((p.stem, lines))

    convention_problems = apply_conventions(values, load_conventions(), {p.stem for p in tables + claims})
    problems = [f"MISMATCH at {v['place']}: printed {v['printed']}, recomputed {v['value']!r}" for v in values
                if v["cls"] == "mismatch"] + convention_problems + other_problems
    print_sections(values, problems)
    if args.write_claims:
        write_claims_text(all_lines, values)
        write_claims_tables(reads_of)
    return print_summary(values, uncovered_total, convention_problems, other_problems, args.only is None)


if __name__ == "__main__":
    sys.exit(main())
