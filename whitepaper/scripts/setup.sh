#!/usr/bin/env bash
# Install a small TeX Live (TinyTeX) into whitepaper/.tools.
# No sudo, nothing outside this folder. Safe to run again; delete .tools/ to start over.
#
# Not needed if pdflatex and latexmk are already on PATH, for example from
#   sudo apt install latexmk texlive-latex-extra texlive-fonts-extra
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tools="$here/.tools"
release=https://github.com/rstudio/tinytex-releases/releases/download/v2026.11

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    file=TinyTeX-1-linux-x86_64-v2026.11.tar.xz
    sha=5b75befa848deae702ae6fa12ff0eef3f110d7e4e2a979ae99f101eba3c9c70d
    ;;
  Linux-aarch64)
    file=TinyTeX-1-linux-arm64-v2026.11.tar.xz
    sha=b351c365e4085a179c8d76fddadff612d4e4fd16a946953fb8b9d331f4f7344a
    ;;
  *)
    echo "No pinned download for $(uname -s)-$(uname -m). Install TeX Live and put it on PATH." >&2
    exit 1
    ;;
esac

mkdir -p "$tools/download"
archive="$tools/download/$file"
if ! echo "$sha  $archive" | sha256sum --check --status 2>/dev/null; then
  echo "downloading $file"
  curl -fsSL --retry 3 -o "$archive.part" "$release/$file"
  if ! echo "$sha  $archive.part" | sha256sum --check --status; then
    rm -f "$archive.part"
    echo "checksum mismatch: $file" >&2
    exit 1
  fi
  mv "$archive.part" "$archive"
fi

if ! ls "$tools"/tinytex/bin/*/pdflatex >/dev/null 2>&1; then
  mkdir -p "$tools/tinytex"
  tar -xJf "$archive" -C "$tools/tinytex" --strip-components=1
fi

# Keep TeX's caches and config inside .tools instead of the home directory.
export TEXMFHOME="$tools/texmf-home" TEXMFVAR="$tools/texmf-var" TEXMFCONFIG="$tools/texmf-config"
texbin="$(dirname "$(ls "$tools"/tinytex/bin/*/pdflatex | head -1)")"
export PATH="$texbin:$PATH"

# tlmgr refuses to install anything while it is older than the package repository.
tlmgr update --self

# What main.tex and loopmind.sty load, and TinyTeX may not ship. carlisle, mweights,
# oberdiek (centernot) and xpatch are loaded by newtx, which does not declare them.
tlmgr install \
  booktabs caption carlisle enumitem etoolbox fancyhdr fancyvrb float \
  fontaxes geometry hyperref inconsolata kastrup latexmk microtype mweights natbib \
  newtx oberdiek tex-gyre titlesec tools upquote url xcolor xkeyval xpatch xstring

pdflatex --version | head -1
echo "ready: run make in $here"
