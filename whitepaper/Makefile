# make        build loopmind.pdf from docs/whitepaper.md
# make tex    only the LaTeX sources, in build/ (needs no TeX)
# make arxiv  also pack the sources for upload
# make check  build, and fail on any warning
# make setup  install a private TeX in .tools/

# Needs Python 3.11 or newer, and no packages.
PYTHON ?= python3
# Lowest priority, so a build never competes with a training run.
BUILD := nice -n 19 $(PYTHON) -B scripts/build.py

.PHONY: pdf tex arxiv check setup clean distclean

pdf:
	$(BUILD) pdf

tex:
	$(BUILD) tex

arxiv:
	$(BUILD) arxiv

check:
	$(BUILD) pdf --strict

setup:
	scripts/setup.sh

clean:
	rm -rf build loopmind.pdf loopmind-arxiv.tar.gz

distclean: clean
	rm -rf .tools
