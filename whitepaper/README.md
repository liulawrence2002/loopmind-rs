# The paper as a PDF

Builds `docs/whitepaper.md` into LaTeX and a PDF in the style of a machine-learning preprint. The Markdown stays the only source: the build reads it, never writes it, and converts it from scratch each time.

```bash
make setup    # once: a private TeX in .tools/, no sudo (pinned download, current packages)
make          # docs/whitepaper.md -> build/*.tex -> loopmind.pdf
make tex      # only the LaTeX sources in build/ (needs no TeX)
make check    # build, and fail on any warning
make arxiv    # also pack the sources into loopmind-arxiv.tar.gz
make clean    # remove everything generated (make distclean also removes .tools/)
```

A TeX already on `PATH` works in place of `make setup`: `sudo apt install latexmk texlive-latex-extra texlive-fonts-extra`. The conversion needs Python 3.11 or newer and no packages; figures need the system's librsvg and cairo, which a desktop Linux has. Builds run at the lowest priority, so they do not compete with training.

| File | What it is |
| --- | --- |
| `paper.toml` | Author line, status line, repository link, and table captions |
| `references.bib` | Bibliography. `mdcite` is how the Markdown cites the entry |
| `tex/main.tex`, `tex/loopmind.sty` | Document and style. Change these to use a venue's style |
| `scripts/md2tex.py` | Markdown to LaTeX |
| `scripts/svg2pdf.py` | Figures to vector PDF, without the title drawn inside them |
| `scripts/build.py` | Runs the steps and checks the result |
| `build/`, `loopmind.pdf` | Generated, not in git |

## When the Markdown changes

Usually nothing to do but `make`. The build stops, with a line number, on:

- a citation it cannot resolve: add the entry to `references.bib`;
- a section or figure number that is out of order, or a link to a section that does not exist;
- Markdown or a character the converter does not know.

It warns, and still builds, when a table has no caption in `paper.toml`, a caption there matches no table, an item of the paper's reference list is missing from `references.bib`, or an entry there is never cited.

In code marks, a formula made of known symbols (`r = 4`, `s = RMSNorm(Core(s) + e)`) is set as math; the symbols are `MATH_WORDS` in `md2tex.py`. Text marked `**[pending...]**` is printed in red.
