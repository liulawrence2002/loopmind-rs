"""Markdown to LaTeX, for the subset of GitHub Markdown docs/whitepaper.md uses.

Standard library only. Anything outside the subset raises ConvertError with the line it is
on, so a construct this file does not know is never dropped or mis-typeset in silence.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


class ConvertError(Exception):
    pass


ESCAPES = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
    "#": r"\#", "%": r"\%", "_": r"\_", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",
}
GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "η": "eta",
         "θ": "theta", "λ": "lambda", "μ": "mu", "σ": "sigma", "τ": "tau", "φ": "phi"}
SYMBOLS = {"–": "--", "—": "---", "…": r"\ldots{}", "\u00a0": "~",
           "‘": "`", "’": "'", "“": "``", "”": "''",
           "×": r"$\times$", "±": r"$\pm$", "≤": r"$\leq$", "≥": r"$\geq$", "≈": r"$\approx$",
           "←": r"$\leftarrow$", "→": r"$\rightarrow$", "−": "$-$", "·": r"$\cdot$", "°": r"$^\circ$"}
SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺"

# Words a code span may contain and still be set as math: `s = RMSNorm(Core(s) + e)`.
MATH_WORDS = {"r": "r", "s": "s", "e": "e", "d": "d", "T": "T", "max": r"\max", "min": r"\min",
              "Core": r"\mathrm{Core}", "RMSNorm": r"\mathrm{RMSNorm}"}
MATH_SPECIAL = {"d_model": r"d_{\mathrm{model}}"}

# Math written as plain text, mostly in tables: r = 4, 2 + 2r, θ = 10⁶, β = (0.9, 0.95).
TEXT_MATH = re.compile(
    rf"(?P<r>\br = (?P<rn>\d+)\b)"
    rf"|(?P<passes>\b(?P<pn>\d+) \+ (?P<pm>\d+)r\b)"
    rf"|(?P<greek>[{''.join(GREEK)}])(?P<gval> = (?:\([\d., ]+\)|\d[\d.]*[{SUP}]*))?"
    rf"|(?P<pow>\b10[{SUP}]+)"
)
RAW = re.compile("\x01(.*?)\x02", re.S)


def raw(tex):
    """Mark text that is already LaTeX, so the inline parser passes it through."""
    return f"\x01{tex}\x02"


def protect(tex):
    """After \\item or \\\\, a leading [ would be read as an optional argument."""
    return "{}" + tex if tex.startswith("[") else tex


def slugify(heading):
    """The anchor GitHub gives a heading."""
    text = re.sub(r"[`*]", "", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def strip_marks(text):
    """A table cell as plain text: no citations, code marks, or emphasis."""
    return re.sub(r"[`*]", "", RAW.sub("", text)).strip()


@dataclass
class Context:
    doc_dir: Path                  # where the Markdown lives; link targets are relative to it
    repo_root: Path
    repo_url: str = ""
    tables: list = field(default_factory=list)   # entries of paper.toml
    warnings: list = field(default_factory=list)
    figures: list = field(default_factory=list)  # (source path, output stem)
    labels: set = field(default_factory=set)
    refs: set = field(default_factory=set)
    used_tables: set = field(default_factory=set)
    section: int = 0
    subsection: int = 0


# ---------------------------------------------------------------- inline

def escape_text(text):
    out = []
    for i, ch in enumerate(text):
        if ch in ESCAPES:
            out.append(ESCAPES[ch])
        elif ch in SYMBOLS:
            out.append(SYMBOLS[ch])
        elif ch == '"':
            before = text[i - 1] if i else " "
            out.append("``" if before.isspace() or before in "([–—-" else "''")
        elif ord(ch) < 128 or (ord(ch) < 0x180 and unicodedata.category(ch)[0] == "L"):
            out.append(ch)
        else:
            raise ConvertError(f"no LaTeX for character {ch!r} (U+{ord(ch):04X}); add it to md2tex.py")
    return "".join(out)


def super_tex(text):
    return re.sub(f"([{SUP}]+)", lambda m: "^{" + m[1].translate(SUPER) + "}", text)


def text_tex(text):
    out, pos = [], 0
    for m in TEXT_MATH.finditer(text):
        out.append(escape_text(text[pos:m.start()]))
        if m["r"]:
            out.append(f"$r = {m['rn']}$")
        elif m["passes"]:
            out.append(f"${m['pn']} + {m['pm']}r$")
        elif m["greek"]:
            out.append(f"$\\{GREEK[m['greek']]}{super_tex(m['gval'] or '')}$")
        else:
            out.append(f"${super_tex(m['pow'])}$")
        pos = m.end()
    out.append(escape_text(text[pos:]))
    return "".join(out)


def code_math(code):
    """LaTeX math for a code span that is really a formula, else None."""
    if code in MATH_SPECIAL:
        return MATH_SPECIAL[code]
    if not re.fullmatch(r"[A-Za-z0-9 .,+\-=()←]+", code):
        return None
    out = []
    for token in re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?|←|\s+|.", code):
        if token.isalpha():
            if token not in MATH_WORDS:
                return None
            out.append(MATH_WORDS[token])
        else:
            out.append(r" \leftarrow " if token == "←" else token)
    tex = "".join(out)
    return tex if any(c.isalpha() for c in code) else None


def code_tex(code):
    math = code_math(code)
    if math is not None:
        return f"${math}$"
    tex = "".join(ESCAPES.get(c, c) for c in code)
    if any(ord(c) > 126 for c in code):
        raise ConvertError(f"non-ASCII character in code span `{code}`")
    tex = tex.replace("-", "{-}").replace("'", r"\textquotesingle{}")
    # Let long paths break after a slash, an underscore, or a hyphen.
    tex = re.sub(r"(/|\\_|\{-\})(?=[^\s/])", r"\1\\allowbreak{}", tex)
    return rf"\code{{{tex}}}"


def url_tex(url):
    return url.replace("\\", "").replace("%", r"\%").replace("#", r"\#").replace("&", r"\&").replace("_", r"\_")


def link_tex(text, target, ctx, footnotes):
    if target.startswith("#"):
        slug = target[1:]
        ctx.refs.add(slug)
        if re.fullmatch(r"Section [\d.]+", text):
            return rf"\secref{{sec:{slug}}}"
        return rf"\hyperref[sec:{slug}]{{{inline(text, ctx, footnotes)}}}"
    if re.match(r"https?://", target):
        return rf"\href{{{url_tex(target)}}}{{{inline(text, ctx, footnotes)}}}"

    # A file in the repository: print its path, and link it if the repository URL is set.
    file, _, anchor = target.partition("#")
    path = (ctx.doc_dir / file).resolve()
    try:
        rel = path.relative_to(ctx.repo_root).as_posix()
    except ValueError:
        raise ConvertError(f"link target outside the repository: {target}")
    if not path.exists():
        ctx.warnings.append(f"link target does not exist: {target}")
    shown = rel + ("/" if file.endswith("/") else "")
    for prefix in (shown, rel, path.name):
        if text.startswith(prefix):
            body, named = code_tex(shown) + inline(text[len(prefix):], ctx, footnotes), True
            break
    else:
        body, named = inline(text, ctx, footnotes), False
    if ctx.repo_url:
        kind = "tree" if file.endswith("/") else "blob"
        url = f"{ctx.repo_url.rstrip('/')}/{kind}/main/{rel}" + (f"#{anchor}" if anchor else "")
        body = rf"\href{{{url_tex(url)}}}{{{body}}}"
    if not named and footnotes:
        body += rf"\footnote{{{code_tex(shown)}}}"
    return body


TOKEN = re.compile(
    "(?P<raw>\x01.*?\x02)"
    r"|`(?P<code>[^`]+)`"
    r"|(?P<image>!\[)"
    r"|\[(?P<text>[^\]]+)\]\((?P<target>[^)\s]+)\)"
    r"|\*\*(?P<bold>.+?)\*\*"
    r"|\*(?P<em>[^*\s](?:[^*]*[^*\s])?)\*",
    re.S,
)


def inline(text, ctx, footnotes=True):
    out, pos = [], 0
    for m in TOKEN.finditer(text):
        out.append(text_tex(text[pos:m.start()]))
        pos = m.end()
        if m["raw"]:
            out.append(m["raw"][1:-1])
        elif m["code"]:
            out.append(code_tex(m["code"]))
        elif m["image"]:
            raise ConvertError("an image inside a paragraph; put it in a paragraph of its own")
        elif m["text"]:
            out.append(link_tex(m["text"], m["target"], ctx, footnotes))
        elif m["bold"]:
            inner = inline(m["bold"], ctx, footnotes)
            out.append(rf"\pending{{{inner}}}" if m["bold"].startswith("[pending") else rf"\textbf{{{inner}}}")
        else:
            out.append(rf"\emph{{{inline(m['em'], ctx, footnotes)}}}")
    rest = text[pos:]
    if "`" in rest or "**" in rest:
        raise ConvertError(f"unmatched ` or ** near: {rest.strip()[:60]!r}")
    out.append(text_tex(rest))
    return "".join(out)


# ---------------------------------------------------------------- tables

def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", line)]


SEPARATOR = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")


def wrap_header(cell, width=12):
    """Break a header into short lines, keeping `r = 4` whole."""
    lines, current = [], ""
    for word in re.findall(r"r = \d+|\S+", cell):
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    return lines + [current]


def table_tex(rows, aligns, ctx):
    head, body = rows[0], rows[1:]
    if any(len(r) != len(head) for r in body):
        raise ConvertError(f"table rows of different lengths under header {head}")
    key = (strip_marks(head[0]), strip_marks(body[0][0]) if body else "")
    entry = next((t for t in ctx.tables if (t["head"], t["row"]) == key), None)
    if entry is None:
        ctx.warnings.append(f"table {key} has no caption in paper.toml")
    else:
        ctx.used_tables.add(key)

    cols = [list(c) for c in zip(*rows)]
    widths = [max(len(strip_marks(c)) for c in col) for col in cols]
    numeric = [a == "r" for a in aligns]
    # Header widths of number columns do not count: they wrap.
    body_widths = [max((len(strip_marks(c)) for c in col[1:]), default=0) if num else w
                   for col, num, w in zip(cols, numeric, widths)]
    wide = sum(body_widths) + 2 * len(cols) > 88
    if entry and entry.get("cols"):
        spec = entry["cols"]
    elif wide:
        longest = max(range(len(cols)), key=lambda i: body_widths[i])
        spec = "".join("X" if i == longest else a for i, a in enumerate(aligns))
    else:
        spec = "".join(aligns)
    size = r"\footnotesize\setlength{\tabcolsep}{3pt}" if wide and len(cols) >= 6 else r"\small"

    def header(i, cell):
        lines = wrap_header(cell) if numeric[i] and len(cell) > 12 else [cell]
        parts = [inline(p, ctx, False) if p != "r" else "$r$" for p in lines]
        return rf"\headcell{{{(chr(92) * 2).join(parts)}}}" if len(parts) > 1 else parts[0]

    def cell_tex(cell):
        return "$r$" if cell in ("r", "`r`") else inline(cell.replace("\\|", "|"), ctx, False)

    lines = [" & ".join(header(i, c) for i, c in enumerate(head)) + r" \\", r"\midrule"]
    lines += [protect(" & ".join(cell_tex(c) for c in row)) + r" \\" for row in body]
    if "X" in spec:
        begin, end = rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}{spec}@{{}}}}", r"\end{tabularx}"
    else:
        begin, end = rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\end{tabular}"
    inner = "\n".join([begin, r"\toprule", *lines, r"\bottomrule", end])
    if entry is None:
        return f"\\begin{{center}}\n{size}\n{inner}\n\\end{{center}}"
    caption = inline(entry["caption"], ctx, False)
    return "\n".join([r"\begin{table}[H]", r"\centering", size, rf"\caption{{{caption}}}",
                      rf"\label{{tab:{entry['label']}}}", inner, r"\end{table}"])


# ---------------------------------------------------------------- blocks

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
ITEM = re.compile(r"^(\s*)([-*+]|\d+[.)])(\s+)(?=\S)")
IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)$")
CAPTION = re.compile(r"^\*Figure (\d+)\.\s+(.*)\*$", re.S)


def indent_of(line):
    return len(line) - len(line.lstrip(" "))


def starts_block(line, following):
    m = ITEM.match(line)
    return bool(
        line.startswith("```") or HEADING.match(line)
        or (m and (m[2] in "-*+" or m[2] in ("1.", "1)")))
        or (line.lstrip().startswith("|") and SEPARATOR.match(following or ""))
    )


def convert(lines, ctx, first=1):
    """LaTeX for Markdown lines. `first` is the line number of lines[0], for messages."""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        try:
            tex, i = block(lines, i, ctx, first)
        except ConvertError as err:
            message = str(err)
            raise ConvertError(message if message.startswith("line ") else f"line {first + i}: {message}")
        out.append(tex)
    return "\n\n".join(out)


def block(lines, i, ctx, first):
    line = lines[i]
    if line.startswith("```"):
        end = next((j for j in range(i + 1, len(lines)) if lines[j].startswith("```")), None)
        if end is None:
            raise ConvertError("code block without an end")
        body = "\n".join(lines[i + 1:end])
        if "\\end{codeblock}" in body or any(ord(c) > 126 for c in body):
            raise ConvertError("code block has a non-ASCII character or \\end{codeblock}")
        return f"\\begin{{codeblock}}\n{body}\n\\end{{codeblock}}", end + 1

    if HEADING.match(line):
        return heading(line, ctx), i + 1

    if line.lstrip().startswith("|"):
        if i + 1 >= len(lines) or not SEPARATOR.match(lines[i + 1]):
            raise ConvertError("a line starting with | that is not a table")
        rule = split_row(lines[i + 1])
        aligns = ["r" if c.endswith(":") and not c.startswith(":") else
                  "c" if c.startswith(":") and c.endswith(":") else "l" for c in rule]
        j, rows = i + 2, [split_row(line)]
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            rows.append(split_row(lines[j]))
            j += 1
        if len(rows[0]) != len(aligns):
            raise ConvertError("table header and rule have different lengths")
        return table_tex(rows, aligns, ctx), j

    if ITEM.match(line):
        return list_tex(lines, i, ctx, first)

    if re.match(r"^\s{0,3}(>|<[A-Za-z!/])", line) or re.match(r"^\s*([-*_])(\s*\1){2,}\s*$", line):
        raise ConvertError(f"unsupported Markdown: {line.strip()[:60]!r}")
    if indent_of(line) >= 4:
        raise ConvertError("indented code block; use ``` instead")

    j = i + 1
    while j < len(lines) and lines[j].strip() and not starts_block(
            lines[j], lines[j + 1] if j + 1 < len(lines) else ""):
        if re.match(r"^\s*(=+|-+)\s*$", lines[j]):
            raise ConvertError("underlined heading; use # instead")
        j += 1
    text = "\n".join(s.strip() for s in lines[i:j])
    image = IMAGE.match(text)
    if image:
        return figure(image, lines, j, ctx)
    return inline(text, ctx), j


def heading(line, ctx):
    m = HEADING.match(line)
    level, text = len(m[1]), m[2]
    slug = slugify(text)
    if slug in ctx.labels:
        raise ConvertError(f"two headings with the anchor #{slug}")
    ctx.labels.add(slug)
    number = re.match(r"^(\d+(?:\.\d+)?)\.?\s+(.*)$", text)
    if level == 2:
        ctx.section, ctx.subsection, expect = ctx.section + 1, 0, f"{ctx.section + 1}"
    elif level == 3:
        ctx.subsection += 1
        expect = f"{ctx.section}.{ctx.subsection}"
    else:
        raise ConvertError(f"heading level {level} is not used in the paper")
    if not number or number[1] != expect:
        raise ConvertError(f"heading {text!r} should be numbered {expect}")
    command = "section" if level == 2 else "subsection"
    return rf"\{command}{{{inline(number[2], ctx, False)}}}" + f"\n\\label{{sec:{slug}}}"


def figure(image, lines, j, ctx):
    while j < len(lines) and not lines[j].strip():
        j += 1
    end = j
    while end < len(lines) and lines[end].strip():
        end += 1
    caption = CAPTION.match("\n".join(lines[j:end]))
    number = len(ctx.figures) + 1
    if not caption:
        raise ConvertError(f"figure {image[2]} needs a caption paragraph: *Figure {number}. ...*")
    if int(caption[1]) != number:
        raise ConvertError(f"figure {image[2]} is number {number} but its caption says {caption[1]}")
    source = (ctx.doc_dir / image[2]).resolve()
    if not source.exists():
        raise ConvertError(f"missing figure {image[2]}")
    ctx.figures.append((source, source.stem))
    return "\n".join([
        r"\begin{figure}[htbp]", r"\centering",
        rf"\includegraphics[width=0.92\linewidth]{{figures/{source.stem}.pdf}}",
        rf"\caption{{{inline(caption[2], ctx, False)}}}", rf"\label{{fig:{number}}}", r"\end{figure}",
    ]), end


def list_tex(lines, i, ctx, first):
    start = ITEM.match(lines[i])
    base, ordered = len(start[1]), start[2][0].isdigit()
    number = int(start[2][:-1]) if ordered else 0
    items = []
    while i < len(lines):
        m = ITEM.match(lines[i])
        if not m or len(m[1]) != base or m[2][0].isdigit() != ordered:
            break
        if ordered and int(m[2][:-1]) != number + len(items):
            raise ConvertError(f"line {first + i}: list item {m[2]} should be {number + len(items)}.")
        offset = m.end()
        content, begin = [lines[i][offset:]], i
        i += 1
        while i < len(lines):
            if not lines[i].strip():
                # A blank line continues the item only if indented text follows.
                k = i
                while k < len(lines) and not lines[k].strip():
                    k += 1
                if k < len(lines) and indent_of(lines[k]) >= offset:
                    content += [""] * (k - i)
                    i = k
                    continue
                if k < len(lines) and ITEM.match(lines[k]) and indent_of(lines[k]) == base:
                    i = k
                break
            if indent_of(lines[i]) >= offset:
                content.append(lines[i][offset:])
            elif ITEM.match(lines[i]) or starts_block(lines[i], lines[i + 1] if i + 1 < len(lines) else ""):
                break
            else:
                content.append(lines[i].strip())
            i += 1
        items.append(convert(content, ctx, first + begin))
    env = "enumerate" if ordered else "itemize"
    option = f"[start={number}]" if ordered and number != 1 else ""
    body = "\n".join(rf"\item {protect(text)}" for text in items)
    return f"\\begin{{{env}}}{option}\n{body}\n\\end{{{env}}}", i
