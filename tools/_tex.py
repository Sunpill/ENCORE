"""Minimal reader for the LaTeX tables of the paper (paper/tables/*.tex).

Written for the artifact release; it is not part of any measured pipeline.

rows(path) returns the body of the first tabular as a list of rows, each a list of cleaned cell strings.
Formatting commands (bold, colour, multirow, citations, math mode, thousands separators) are removed so that
a printed cell such as  \\textcolor{blue}{\\textbf{1{,}031.89}}  becomes  1031.89 .
"""
import re
from pathlib import Path

_RULES = re.compile(r"\\(toprule|midrule|bottomrule|hline)\b|\\cmidrule(\([^)]*\))?\{[^}]*\}|\\addlinespace(\[[^\]]*\])?")


def _strip_comments(text):
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            continue
        m = re.search(r"(?<!\\)%", line)
        out.append(line[:m.start()] if m else line)
    return "\n".join(out)


def _group(s, i):
    """s[i] == '{': return (content, index after the closing brace)."""
    assert s[i] == "{", s[i:i + 20]
    depth, j = 0, i
    while True:
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1


def _unwrap(s, name, nargs, keep):
    """Replace every \\name{a1}...{an} by its argument number `keep` (0-based), or by '' if keep is None."""
    token = "\\" + name
    out, i = "", 0
    while True:
        j = s.find(token, i)
        if j < 0:
            return out + s[i:]
        k = j + len(token)
        if k < len(s) and (s[k].isalpha()):  # a longer command name
            out += s[i:k]
            i = k
            continue
        args = []
        try:
            for _ in range(nargs):
                while k < len(s) and s[k] in " \n":
                    k += 1
                if s[k] == "[":  # optional argument
                    k = s.index("]", k) + 1
                a, k = _group(s, k)
                args.append(a)
        except (AssertionError, IndexError, ValueError):
            out += s[i:j + len(token)]
            i = j + len(token)
            continue
        out += s[i:j] + ("" if keep is None else args[keep])
        i = k


def clean(cell):
    """Remove formatting from one cell."""
    s = cell
    for _ in range(6):
        before = s
        s = _unwrap(s, "textcolor", 2, 1)
        s = _unwrap(s, "textbf", 1, 0)
        s = _unwrap(s, "emph", 1, 0)
        s = _unwrap(s, "textit", 1, 0)
        s = _unwrap(s, "texttt", 1, 0)
        s = _unwrap(s, "mathrm", 1, 0)
        s = _unwrap(s, "mathsf", 1, 0)
        s = _unwrap(s, "multirow", 3, 2)
        s = _unwrap(s, "makecell", 1, 0)
        s = _unwrap(s, "phantom", 1, None)
        s = _unwrap(s, "hphantom", 1, None)
        if s == before:
            break
    s = re.sub(r"~?\\cite\{([^}]*)\}", r" [\1]", s)
    s = re.sub(r"~?\\ref\{([^}]*)\}", r" <\1>", s)
    s = s.replace("\\ours{}", "ENCORE").replace("\\ours", "ENCORE")
    s = s.replace("{,}", "").replace("\\,", "").replace("~", " ").replace("\\%", "%").replace("\\&", "&")
    s = s.replace("\\times", "x").replace("\\to", "->").replace("\\dagger", "+").replace("\\Delta", "Delta")
    s = s.replace("$", "").replace("{", "").replace("}", "").replace("\\_", "_").replace("^", "")
    s = re.sub(r"\\(hfill|quad|qquad|hspace\*?\[[^\]]*\]|;|!|:| )", " ", s)
    s = s.replace("−", "-").replace("–", "-")
    return " ".join(s.split())


def _split_cells(row):
    cells, depth, cur, i = [], 0, "", 0
    while i < len(row):
        c = row[i]
        if c == "\\" and i + 1 < len(row):
            cur += row[i:i + 2]
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        if c == "&" and depth == 0:
            cells.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    cells.append(cur)
    return cells


def _expand_multicolumn(cell):
    s = cell.strip()
    if not s.startswith("\\multicolumn"):
        return [cell]
    k = len("\\multicolumn")
    n, k = _group(s, k)
    _, k = _group(s, k)
    body, k = _group(s, k)
    return [body + s[k:]] + [""] * (int(n) - 1)


def rows(path, tabular=0):
    """Rows of the tabular number `tabular` in the file: list of lists of cleaned cells."""
    text = _strip_comments(Path(path).read_text(encoding="utf-8"))
    bodies = re.findall(r"\\begin\{tabular\*?\}(.*?)\\end\{tabular\*?\}", text, flags=re.S)
    body = bodies[tabular]
    # drop the column specification (and a width argument of tabular*)
    i = 0
    while body[i] in " \n":
        i += 1
    _, i = _group(body, i)
    while body[i] in " \n":
        i += 1
    if body[i] == "{":
        _, j = _group(body, i)
        if "\\\\" not in body[i:j]:
            i = j
    body = _RULES.sub("", body[i:])
    out = []
    for raw in re.split(r"\\\\(?:\[[^\]]*\])?", body):
        if not raw.strip():
            continue
        cells = []
        for c in _split_cells(raw):
            cells.extend(_expand_multicolumn(c))
        out.append([clean(c) for c in cells])
    return out


def number(s):
    """Printed cell -> float, or None when the cell is not a number."""
    t = s.replace(",", "").replace("+", "").replace("x", "").replace("%", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def decimals(s):
    """Number of digits printed after the decimal point."""
    t = s.replace(",", "").strip().rstrip("x%")
    return len(t.split(".")[1]) if "." in t else 0


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]:
        r = rows(f)
        print(f, len(r), "rows")
        for x in r:
            print("   ", x)
