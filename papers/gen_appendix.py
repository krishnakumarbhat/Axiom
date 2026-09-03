"""papers/gen_appendix.py — minimal Markdown -> LaTeX converter for Paper 3 appendices.

Usage: python3 papers/gen_appendix.py <in.md> <out.tex> <base-section-cmd>
Only the constructs used in S1-S6/worklog/equations.md are supported:
ATX headers, fenced code, pipe tables (-> verbatim, byte-faithful),
dash bullets (-> itemize), **bold**, `code`, $math$ passthrough with
selective escaping outside math spans. Tables stay verbatim deliberately:
they contain math + pipes that no regex table parser survives.
"""
import re
import sys


def split_math(line):
    """Split line into (is_math, text) spans on $...$ and $$...$$."""
    # ponytail: unpaired $ (prices, shell vars) is literal text, not math;
    # guessing math spans from an odd count corrupts the whole file.
    if line.count("$") % 2 == 1:
        return [(False, line)]
    parts, buf, i, in_math, dbl = [], "", 0, False, False
    while i < len(line):
        if not in_math and line.startswith("$$", i):
            if buf:
                parts.append((False, buf))
                buf = ""
            in_math, dbl, i = True, True, i + 2
        elif not in_math and line[i] == "$":
            if buf:
                parts.append((False, buf))
                buf = ""
            in_math, dbl, i = True, False, i + 1
        elif in_math and dbl and line.startswith("$$", i):
            parts.append((True, buf))
            buf, in_math, i = "", False, i + 2
        elif in_math and not dbl and line[i] == "$":
            parts.append((True, buf))
            buf, in_math, i = "", False, i + 1
        else:
            buf += line[i]
            i += 1
    if buf:
        parts.append((in_math, buf))
    return parts


# Placeholder discipline (all module-level): raw source braces and backslashes
# are parked as \x00 (backslash) / \x05 \x06 (braces) during escaping and
# converted to real LaTeX only once, at the end of inline(). Stashed macros
# live in \x01N\x02 tokens whose real braces never meet the escaper.
_BS, _BO, _BC = "\x00", "\x05", "\x06"


def esc_text(s):
    s = s.replace("\\", _BS)
    for a, b in [("&", "\\&"), ("#", "\\#"), ("_", "\\_"), ("%", "\\%"),
                 ("$", "\\$"), ("{", _BO), ("}", _BC),
                 ("~", "\\textasciitilde" + _BO + _BC),
                 ("^", "\\textasciicircum" + _BO + _BC)]:
        s = s.replace(a, b)
    return s


def finalize(s):
    return s.replace(_BS, "\\textbackslash{}").replace(_BO, "{").replace(
        _BC, "}")


def macro_arg(s):
    """Fully-final macro argument (real braces): raw braces escaped with
    placeholder discipline so inserted macros keep intact braces."""
    s = s.replace("\\", _BS)
    for a, b in [("&", "\\&"), ("#", "\\#"), ("_", "\\_"), ("%", "\\%"),
                 ("$", "\\$"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde" + _BO + _BC),
                 ("^", "\\textasciicircum" + _BO + _BC)]:
        s = s.replace(a, b)
    return s.replace(_BS, "\\textbackslash{}").replace(_BO, "{").replace(
        _BC, "}")


def inline(line):
    out = []
    for is_math, span in split_math(line):
        if is_math:
            out.append("$" + span + "$")
            continue
        st: dict = {}
        def keep(lx: str) -> str:
            k = "\x01%d\x02" % len(st)
            st[k] = lx
            return k
        span = re.sub(r"`([^`]+)`",
                      lambda m: keep("\\texttt{" + macro_arg(m.group(1)) + "}"),
                      span)
        span = re.sub(r"\*\*([^*]+)\*\*",
                      lambda m: keep("\\textbf{" + macro_arg(m.group(1)) + "}"),
                      span)
        span = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)",
                      lambda m: keep("\\textit{" + macro_arg(m.group(1)) + "}"),
                      span)
        span = re.sub(r"\[([^\]]+)\]\(([^)]+)\)",
                      lambda m: keep(macro_arg(m.group(1)) + " \\url{"
                      + m.group(2).replace("%", "\\%").replace("#", "\\#")
                      + "}"), span)
        # remainder: stashed macros are placeholder tokens (no braces), so
        # esc_text output needs no further brace pass; finalize restores all.
        span = esc_text(span)
        for k, lx in st.items():
            span = span.replace(k, lx)
        out.append(finalize(span))
    return "".join(out)


def convert(md_text):
    lines = md_text.split("\n")
    tex, i, in_item = [], 0, False
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            if in_item:
                tex.append("\\end{itemize}")
                in_item = False
            tex.append("\\begin{verbatim}")
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                tex.append(lines[i].replace("\t", "  "))
                i += 1
            tex.append("\\end{verbatim}")
            i += 1
            continue
        if line.strip().startswith("|"):
            if in_item:
                tex.append("\\end{itemize}")
                in_item = False
            tex.append("{\\small\\begin{verbatim}")
            while i < len(lines) and lines[i].strip().startswith("|"):
                tex.append(lines[i])
                i += 1
            tex.append("\\end{verbatim}}")
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            if in_item:
                tex.append("\\end{itemize}")
                in_item = False
            lvl = {1: "section*", 2: "subsection*",
                   3: "subsubsection*", 4: "paragraph*"}[len(m.group(1))]
            tex.append("\\%s{%s}" % (lvl, inline(m.group(2))))
            i += 1
            continue
        if re.match(r"^\s*-\s+", line):
            if not in_item:
                tex.append("\\begin{itemize}")
                in_item = True
            tex.append("\\item " + inline(re.sub(r"^\s*-\s+", "", line)))
            i += 1
            continue
        if in_item:
            tex.append("\\end{itemize}")
            in_item = False
        if line.strip() == "":
            tex.append("")
        else:
            tex.append(inline(line) + "\n")
        i += 1
    if in_item:
        tex.append("\\end{itemize}")
    return "\n".join(tex)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    with open(src) as f:
        md = f.read()
    with open(dst, "w") as f:
        f.write("% AUTO-GENERATED by papers/gen_appendix.py from " + src
                + " — do not hand-edit.\n")
        f.write(convert(md))
    print("wrote", dst)
