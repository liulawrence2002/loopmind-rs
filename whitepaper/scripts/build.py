#!/usr/bin/env python3
"""Build the paper from docs/whitepaper.md, which is only read, never written.

  build.py tex      write build/: main.tex and everything it inputs, ready for pdflatex
  build.py pdf      the same, then compile it to loopmind.pdf and check the log
  build.py arxiv    the same, then pack the sources into loopmind-arxiv.tar.gz

--strict turns warnings into a failure.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
from datetime import date
from pathlib import Path

import md2tex
import svg2pdf
from md2tex import ConvertError

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
SOURCE = ROOT / "docs" / "whitepaper.md"
BUILD = HERE / "build"
TOOLS = HERE / ".tools"


def load_bib(path):
    """[(key, how the paper cites it)] from references.bib."""
    entries = []
    for chunk in re.split(r"(?m)^@", path.read_text(encoding="utf-8"))[1:]:
        key = re.match(r"\w+\{([^,\s]+),", chunk)
        cite = re.search(r"mdcite\s*=\s*\{([^}]*)\}", chunk)
        if not key or not cite:
            sys.exit(f"references.bib: entry without a key or mdcite: {chunk[:40]!r}")
        entries.append((key[1], cite[1]))
    return entries


def cite(lines, bib):
    """Replace typed citations with \\citep and \\citet. Returns the lines and the keys used."""
    by_text = {text: key for key, text in bib}
    names = "|".join(re.escape(t) for t in sorted(by_text, key=len, reverse=True))
    group = re.compile(rf"\(((?:{names})(?:; (?:{names}))*)\)")
    textual = re.compile("|".join(
        rf"(?P<k{i}>{re.escape(text.rsplit(', ', 1)[0])} \({text.rsplit(', ', 1)[1]}\))"
        for i, (_, text) in enumerate(bib) if ", " in text))
    used, out, fenced = set(), [], False

    def parenthetical(m):
        texts = m[1].split("; ")
        keys = [by_text[t] for t in texts]
        used.update(keys)
        if all(", " in t for t in texts):
            return md2tex.raw(rf"\citep{{{','.join(keys)}}}")
        # An entry without a year would print an empty one; name its authors only.
        return md2tex.raw("(" + "; ".join(
            rf"\citealp{{{k}}}" if ", " in t else rf"\citeauthor{{{k}}}" for k, t in zip(keys, texts)) + ")")

    def in_text(m):
        key = bib[int(m.lastgroup[1:])][0]
        used.add(key)
        return md2tex.raw(rf"\citet{{{key}}}")

    for number, line in enumerate(lines, 1):
        if line.startswith("```"):
            fenced = not fenced
        if not fenced:
            line = textual.sub(in_text, group.sub(parenthetical, line))
            left = re.search(r"[A-Z]\S+ et al\.[^.]{0,12}|\([A-Z]\w+ and [A-Z]\w+, \d{4}\)", line)
            if left:
                raise ConvertError(f"line {number}: citation {left[0]!r} has no entry in references.bib")
        out.append(line)
    return out, used


def check_references(lines, bib):
    """Every item of the paper's own reference list must be in references.bib."""
    problems = []
    for line in lines:
        item = re.match(r"^- ([^,]+),", line)
        if not item:
            continue
        year = re.search(r"\((\d{4})\)\.", line)
        want = f", {year[1]}" if year else "."
        if not any(re.match(rf"{re.escape(item[1])}( et al\.| and )", text) and text.endswith(want)
                   for _, text in bib):
            problems.append(f"reference list item not in references.bib: {line[2:60]}...")
    return problems


def revision():
    """The commit and date of the Markdown, read from git without touching it."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")  # never take the index lock

    def git(*args):
        result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, env=env)
        return result.stdout.strip() if result.returncode == 0 else ""

    stamp = git("log", "-1", "--format=%cs %h", "--", str(SOURCE))
    when, commit = stamp.split() if stamp else (date.today().isoformat(), "")
    if git("status", "--porcelain", "--", str(SOURCE)):
        when, commit = date.today().isoformat(), f"{commit}, with uncommitted edits"
    day = date.fromisoformat(when)
    return f"{day:%B} {day.day}, {day.year}", commit


def write_tex():
    config = tomllib.loads((HERE / "paper.toml").read_text(encoding="utf-8"))
    bib = load_bib(HERE / "references.bib")
    lines = SOURCE.read_text(encoding="utf-8").split("\n")

    if not lines[0].startswith("# "):
        raise ConvertError("line 1: the paper must start with its title, # ...")
    sections = [i for i, line in enumerate(lines) if line.startswith("## ")]
    starts = {lines[i][3:].strip(): i for i in sections}
    if "Abstract" not in starts or "References" not in starts:
        raise ConvertError("the paper needs '## Abstract' and '## References'")
    abstract, references = starts["Abstract"], starts["References"]
    after_abstract = next(i for i in sections if i > abstract)

    ctx = md2tex.Context(SOURCE.parent, ROOT, config.get("repo", ""), config.get("table", []))
    ctx.warnings += check_references(lines[references:], bib)
    text, used = cite(lines[:references], bib)
    count = sum(1 for line in text if re.match(r"^!\[", line))
    text = [line if line.startswith("*Figure ") else
            re.sub(r"\bFigure (\d+)\b", lambda m: md2tex.raw(rf"\figref{{fig:{m[1]}}}"), line)
            for line in text]
    for line in text:
        for m in re.finditer(r"\\figref\{fig:(\d+)\}", line):
            if int(m[1]) > count:
                raise ConvertError(f"the text mentions Figure {m[1]}, but there are {count} figures")

    # References to sections may point forward, so they are checked after everything is read.
    parts = {
        "note": md2tex.convert(text[1:abstract], ctx, 2),
        "abstract": md2tex.convert(text[abstract + 1:after_abstract], ctx, abstract + 2),
        "body": md2tex.convert(text[after_abstract:], ctx, after_abstract + 1),
    }
    missing = ctx.refs - ctx.labels
    if missing:
        raise ConvertError("links to sections that do not exist: " + ", ".join(sorted(missing)))
    for entry in config.get("table", []):
        if (entry["head"], entry["row"]) not in ctx.used_tables:
            ctx.warnings.append(f"paper.toml has a caption for a table that is gone: "
                                f"{entry['head']} / {entry['row']}")
    ctx.warnings += [f"in references.bib but never cited: {key}" for key, _ in bib if key not in used]

    title = md2tex.inline(lines[0][2:].strip(), ctx, False)
    when, commit = revision()
    footer = " ".join(filter(None, [config.get("status", ""), f"{when}", f"(revision {commit})" if commit else ""]))
    authors = r" \quad ".join(md2tex.inline(a, ctx, False) for a in config["authors"])
    meta = [rf"\title{{{title}}}", rf"\paperauthors{{{authors}}}",
            rf"\paperaffiliation{{{md2tex.inline(config.get('affiliation', ''), ctx, False)}}}",
            rf"\papercontact{{{md2tex.inline(config.get('contact', ''), ctx, False)}}}",
            rf"\paperfooter{{{md2tex.inline(footer, ctx, False)}}}",
            rf"\hypersetup{{pdftitle={{{title}}},pdfauthor={{{', '.join(md2tex.inline(a, ctx, False) for a in config['authors'])}}}}}"]

    shutil.rmtree(BUILD, ignore_errors=True)
    (BUILD / "figures").mkdir(parents=True)
    banner = "% Generated from docs/whitepaper.md by whitepaper/scripts/build.py. Do not edit.\n"
    for name, tex in {"meta": "\n".join(meta), **parts}.items():
        # The trailing % keeps \input from adding a space.
        (BUILD / f"{name}.tex").write_text(f"{banner}{tex}%\n" if name == "note" else f"{banner}{tex}\n",
                                           encoding="utf-8")
    for file in (HERE / "tex").iterdir():
        shutil.copy(file, BUILD / file.name)
    shutil.copy(HERE / "references.bib", BUILD / "references.bib")
    for source, stem in ctx.figures:
        svg2pdf.main(str(source), str(BUILD / "figures" / f"{stem}.pdf"))

    counts = f"{ctx.section} sections, {len(ctx.used_tables)} captioned tables, " \
             f"{len(ctx.figures)} figures, {len(used)} of {len(bib)} references cited"
    print(f"wrote {BUILD.relative_to(ROOT)}/ ({counts})")
    return ctx.warnings


def tex_env():
    """The environment for TeX: .tools first if present, then whatever is on PATH."""
    env = dict(os.environ)
    local = sorted(TOOLS.glob("tinytex/bin/*/pdflatex"))
    if local:
        env["PATH"] = f"{local[0].parent}{os.pathsep}{env['PATH']}"
        for name, folder in [("TEXMFHOME", "texmf-home"), ("TEXMFVAR", "texmf-var"), ("TEXMFCONFIG", "texmf-config")]:
            env[name] = str(TOOLS / folder)
    return env


def compile_pdf():
    env = tex_env()
    for tool in ("pdflatex", "bibtex", "latexmk"):
        if not shutil.which(tool, path=env["PATH"]):
            sys.exit(f"{tool} not found. Run 'make setup' for a private TeX in whitepaper/.tools, or\n"
                     "  sudo apt install latexmk texlive-latex-extra texlive-fonts-extra\n"
                     "The LaTeX sources are in whitepaper/build/ and need no further conversion.")
    result = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", "main.tex"],
        cwd=BUILD, env=env, capture_output=True, text=True, errors="replace")
    log_path = BUILD / "main.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    if result.returncode:
        errors = [line for line in log.split("\n") if re.match(r"^(!|\S+\.(tex|sty|bbl):\d+:)", line)]
        sys.exit("pdflatex failed:\n  " + "\n  ".join(errors[:10] or (result.stdout + result.stderr).split("\n")[-15:])
                 + f"\nfull log: {log_path}")
    warnings = re.findall(r"(?:Reference|Citation) `[^']+'[^\n]*undefined", log)
    warnings += re.findall(r"Missing character:[^\n]*", log)
    for m in re.finditer(r"Overfull \\hbox \((\d+\.\d+)pt too wide\)([^\n]*)", log):
        if float(m[1]) > 5:
            warnings.append(f"text runs {m[1]}pt into the margin{m[2]}")
    blg = BUILD / "main.blg"
    if blg.exists():
        warnings += [line for line in blg.read_text(errors="replace").split("\n")
                     if line.startswith("Warning--") and not re.search(r"empty (year|journal|pages|booktitle)|gao-harness", line)]
    shutil.copy(BUILD / "main.pdf", HERE / "loopmind.pdf")
    pages = re.search(r"Output written on \S+ \((\d+) pages", log)
    print(f"wrote {(HERE / 'loopmind.pdf').relative_to(ROOT)}" + (f" ({pages[1]} pages)" if pages else ""))
    return warnings


def pack():
    target = HERE / "loopmind-arxiv.tar.gz"
    names = ["main.tex", "loopmind.sty", "meta.tex", "note.tex", "abstract.tex", "body.tex",
             "references.bib", "main.bbl", *(f"figures/{p.name}" for p in sorted((BUILD / "figures").iterdir()))]
    with tarfile.open(target, "w:gz") as tar:
        for name in names:
            def scrub(info):  # no local user names or ids in the archive
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                return info
            tar.add(BUILD / name, arcname=name, filter=scrub)
    print(f"wrote {target.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["tex", "pdf", "arxiv"], nargs="?", default="pdf")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    try:
        warnings = write_tex()
    except ConvertError as err:
        sys.exit(f"{SOURCE.relative_to(ROOT)}: {err}")
    if args.what != "tex":
        warnings += compile_pdf()
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if warnings and args.strict:
        sys.exit(1)
    if args.what == "arxiv":
        pack()


if __name__ == "__main__":
    main()
