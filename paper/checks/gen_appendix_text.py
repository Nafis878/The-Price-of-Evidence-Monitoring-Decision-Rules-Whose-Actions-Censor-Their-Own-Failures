"""Convert docs/PREREGISTRATION.md and REPRODUCE.md to LaTeX verbatim-in-content, so that the appendix
reproduces them without retyping.

    python checks/gen_appendix_text.py <project_root>     # writes tables/app_prereg.tex, tables/app_reproduce.tex
"""
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("..")
UNI = {"≤": r"$\le$", "≥": r"$\ge$", "∈": r"$\in$", "×": r"$\times$", "→": r"$\to$", "–": "--", "—": "---"}


def esc_plain(t):
    t = t.replace("\\", r"\textbackslash{}")
    for ch in "&%#_{}$":
        t = t.replace(ch, "\\" + ch) if ch != "\\" else t
    t = t.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    t = t.replace("<", r"\textless{}").replace(">", r"\textgreater{}")
    for k, v in UNI.items():
        t = t.replace(k, v)
    return t


def inline(t):
    out, pos = [], 0
    for m in re.finditer(r"`([^`]+)`|\*\*(.+?)\*\*", t):
        out.append(esc_plain(t[pos:m.start()]))
        if m.group(1) is not None:
            out.append(r"\texttt{" + esc_plain(m.group(1)).replace("--", "-{}-").replace("/", r"/\allowbreak{}") + "}")
        else:
            out.append(r"\textbf{" + inline(m.group(2)) + "}")
        pos = m.end()
    out.append(esc_plain(t[pos:]))
    return "".join(out)


def convert(lines, top_as="paragraph"):
    out, depth, i, para = [], 0, 0, []

    def close_to(d):
        nonlocal depth
        while depth > d:
            out.append("  " * (depth - 1) + r"\end{itemize}")
            depth -= 1

    def flush():
        nonlocal para
        if para:
            out.append(inline(" ".join(para)) + "\n")
            para = []
    while i < len(lines):
        l = lines[i].rstrip("\n")
        if l.startswith("```"):
            flush(); close_to(0)
            j = i + 1
            block = []
            while not lines[j].startswith("```"):
                block.append(lines[j].rstrip("\n")); j += 1
            out.append(r"{\footnotesize\begin{verbatim}")
            for b in block:                                   # layout only: squeeze runs of spaces, wrap at 100 chars
                b = re.sub(r"(?<=\S) {2,}", "  ", b)
                while len(b) > 84:
                    cut = b.rfind(" ", 0, 82)
                    out.append(b[:cut].rstrip() + " \\"); b = "      " + b[cut + 1:].lstrip()
                out.append(b)
            out.append(r"\end{verbatim}}")
            i = j + 1
            continue
        if l.lstrip().startswith("|"):
            flush(); close_to(0)
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            head, body = rows[0], rows[2:]
            n = len(head)
            out.append(r"\begin{center}\footnotesize\begin{tabular}{@{}" + "p{%.2f\\linewidth}" % (0.92 / n) * n + "@{}}\\toprule")
            out.append(" & ".join(inline(h) for h in head) + r" \\ \midrule")
            out += [" & ".join(inline(c) for c in r) + r" \\" for r in body]
            out.append(r"\bottomrule\end{tabular}\end{center}")
            continue
        m = re.match(r"^(#+)\s+(.*)$", l)
        if m:
            flush(); close_to(0)
            lvl = len(m.group(1))
            cmd = {1: top_as, 2: "paragraph", 3: "paragraph"}[min(lvl, 3)]
            out.append("\\%s{%s}" % (cmd, inline(m.group(2))) + ("\\leavevmode\\par" if cmd == "paragraph" else ""))
            i += 1
            continue
        m = re.match(r"^(\s*)- (.*)$", l)
        if m:
            flush()
            d = len(m.group(1)) // 2 + 1
            close_to(d)
            while depth < d:
                out.append("  " * depth + r"\begin{itemize}")
                depth += 1
            text = [m.group(2)]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^\s*- ", lines[i]) and lines[i].startswith(" ") \
                    and not lines[i].lstrip().startswith("|"):
                text.append(lines[i].strip()); i += 1
            out.append("  " * depth + r"\item " + inline(" ".join(text)))
            continue
        if not l.strip():
            flush()
            # a blank line ends a list only if the next non-blank line is not a bullet
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j >= len(lines) or not re.match(r"^\s*- ", lines[j]):
                close_to(0)
            i += 1
            continue
        if depth and l.startswith("  "):                       # paragraph inside a list item
            out.append("  " * depth + inline(l.strip()))
            i += 1
            continue
        close_to(0)
        para.append(l.strip())
        i += 1
    flush(); close_to(0)
    return "\n".join(out) + "\n"


for src, dst in (("docs/PREREGISTRATION.md", "app_prereg.tex"), ("REPRODUCE.md", "app_reproduce.tex")):
    L = (ROOT / src).read_text(encoding="utf-8").splitlines(True)
    tex = "%% generated by checks/gen_appendix_text.py from %s (content unchanged)\n" % src + convert(L)
    Path("tables", dst).write_text(tex, encoding="utf-8")
    print("wrote", dst, len(tex))
