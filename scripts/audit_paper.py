#!/usr/bin/env python3
"""Check every cell of every results table in Section 5 of docs/whitepaper.md against the
saved result files.

    python3 scripts/audit_paper.py

A cell that does not match, a row or table this script does not know, and a result file
that is missing are all failures. It never passes a cell by skipping it: the summary gives
the number of cells checked and the number in the tables, and they must be equal. A new
table or row needs an entry in TABLES. Needs runs/, so CI only runs its tests.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LOOPED, ONCE, BEST = "r4", "r1", "best"




# (section, which table in it) -> {row label: (stage, loop count of the single-number columns)}
TABLES = {
    ("5.1", 0): {"Loss": ("wp-loop4", BEST)},
    ("5.1", 1): {name: ("wp-loop4", task) for name, task in {
        "BLiMP": "blimp", "ARC-Easy": "arc_easy", "PIQA": "piqa", "HellaSwag": "hellaswag", "SciQ": "sciq",
        "ARC-Challenge": "arc_challenge", "OpenBookQA": "openbookqa", "LAMBADA": "lambada"}.items()},
    ("5.2", 0): {"LoopMind (mean 4), best `r` (4)": ("wp-loop4", LOOPED), "LoopMind (mean 4), `r = 1`": ("wp-loop4", ONCE),
                 "No recurrence": ("wp-noloop", ONCE)},
    ("5.2", 1): {"Looped, state normalized, best `r` (4)": ("wp-abl-statenorm", LOOPED),
                 "Looped, state normalized, `r = 1`": ("wp-abl-statenorm", ONCE),
                 "The same model trained to run once": ("wp-statenorm-noloop", ONCE),
                 "No recurrence, no norm (from above)": ("wp-noloop", ONCE)},
    ("5.2", 2): {"Looped, state normalized, 50M tokens": ("wp-abl-statenorm", LOOPED), "Single pass, 50M tokens": ("wp-noloop", ONCE),
                 "Single pass, 126M tokens (equal time)": ("wp-time-baseline", ONCE)},
    ("5.3", 0): {"Unshared, 10 layers": ("wp-unshared", ONCE), "Looped, state normalized, `r = 4`": ("wp-abl-statenorm", LOOPED),
                 "LoopMind as designed, `r = 4`": ("wp-loop4", LOOPED)},
    ("5.4", 0): {"LoopMind as designed": ("wp-loop4", LOOPED), "No recurrence": ("wp-noloop", ONCE),
                 "State normalization": ("wp-abl-statenorm", LOOPED), "Fixed loop count of 4": ("wp-abl-fixed4", LOOPED),
                 "Full backpropagation, cap 8": ("wp-abl-fullbptt", LOOPED), "Loop mean 2": ("wp-abl-loop2", LOOPED)},
    ("5.4", 1): {"State normalization alone (variable loops)": ("wp-abl-statenorm", LOOPED), "Fixed loops alone": ("wp-abl-fixed4", LOOPED),
                 "State normalization, run once (no loop)": ("wp-statenorm-noloop", ONCE),
                 "Top-8 with state normalization, run once (no loop)": ("wp-r2-w8-noloop", ONCE),
                 "Control: fixed loops and state normalization": ("wp-r2-base", LOOPED),
                 "Top-8, fixed loops, state normalization": ("wp-r2-w8", LOOPED),
                 "Top-8, state normalization (variable loops)": ("wp-r2b-w8", LOOPED),
                 "Soft routing, state normalization (variable loops)": ("wp-r2b-soft", LOOPED),
                 "Plain recipe, fixed 4 loops": ("wp-r2b-plain4", LOOPED), "Plain recipe, fixed 2 loops": ("wp-r2b-plain2", "r2"),
                 "Deep supervision, state normalization": ("wp-r2b-deep", LOOPED),
                 "Sampled routing in training, state normalization": ("wp-r2b-sampled", LOOPED),
                 "Averaged balance loss, state normalization": ("wp-r2b-balance", LOOPED)},
    ("5.5", 0): {"Loop mean 4": ("wp-loop4", BEST), "Loop mean 8": ("wp-loop8", BEST), "Loop mean 2": ("wp-abl-loop2", BEST),
                 "Loop mean 4, state normalized": ("wp-abl-statenorm", BEST)},
    ("5.7", 0): {"42": ("wp-noloop", ONCE), "7": ("wp-noloop-s7", ONCE)},
}
LITERAL = {("5.3", "Unshared, 10 layers"): "30.0M", ("5.3", "Looped, state normalized, `r = 4`"): "9.91M",
           ("5.3", "LoopMind as designed, `r = 4`"): "9.91M"}


class Results:
    """Result files under runs/. Tests replace it with made-up numbers."""

    def read(self, name):
        return json.loads((ROOT / "runs" / "bench" / name).read_text())

    def losses(self, stage):
        return self.read(f"val-{stage}.json")["loss"]

    def task(self, stage, task):
        report = self.read(f"{stage}.json")
        metric = report["headline"][task]
        return {key: 100 * score[metric] for key, score in report["tasks"][task].items()}, 100 * report["chance"][task]

    def easy(self, stage):
        return {key: 100 * score["acc_norm"] for key, score in self.read(f"quick-{stage}.json")["tasks"]["quick"].items()}

    def speed(self, stage):
        sys.path.insert(0, str(ROOT / "scripts"))
        import whitepaper_report as report
        return float(report.throughput(report.metrics(stage)).replace(",", ""))


def tables_of(text):
    """{(section, index): (header cells, [row cells])} for the tables of Section 5."""
    body = re.split(r"^## 6\. ", re.split(r"^## 5\. Results", text, flags=re.M)[1], flags=re.M)[0]
    found = {}
    for part in re.split(r"^### ", body, flags=re.M)[1:]:
        section, blocks, block = part.split()[0], [], []
        for line in part.splitlines() + [""]:
            if line.startswith("|"):
                block.append([cell.strip() for cell in line.strip().strip("|").split("|")])
            elif block:
                blocks.append(block)
                block = []
        for index, table in enumerate(blocks):
            found[(section, index)] = (table[0], table[2:])
    return found


def expected(results, where, header, label, stage, key):
    """What each cell after the label should read, or None for "must be empty"."""
    out = []
    if where == ("5.1", 1):
        scores, chance = results.task(stage, key)
        top = max(scores, key=lambda k: (round(scores[k], 1), -int(k[1:])))
        best = f"{scores[top]:.1f} ({top[1:]})" if round(scores[top], 1) > 0.1 else f"{scores[top]:.1f}"
        return [f"{chance:.1f}", f"{scores['r1']:.1f}", f"{scores['r4']:.1f}", best]
    losses = results.losses(stage)
    for column in header[1:]:
        loop = re.fullmatch(r"(?:r = )?(\d+)", column)
        if loop:
            value = losses.get(f"r{loop.group(1)}")
            out.append("" if value is None else f"{value:.3f}")
        elif column == "Held-out loss":
            out.append(f"{min(losses.values()) if key == BEST else losses[key]:.3f}")
        elif column.startswith("BLiMP"):
            note = f" (r = {key[1:]})" if key not in (LOOPED, ONCE) else ""
            out.append(f"{results.task(stage, 'blimp')[0][key]:.1f}%{note}")
        elif column.startswith("Easy questions"):
            try:
                note = f" (r = {key[1:]})" if key not in (LOOPED, ONCE) else ""
                out.append(f"{results.easy(stage)[key]:.1f}%{note}")
            except FileNotFoundError:
                out.append("")
        elif column == "Training tokens/s":
            # A row for the same run at another loop count leaves its speed blank.
            blank = key == ONCE and len(losses) > 1
            out.append("" if blank else f"{round(results.speed(stage), -2):,.0f}")
        elif column == "Parameters":
            out.append(LITERAL[(where[0], label)])
        else:
            raise KeyError(f"unknown column {column!r}")
    return out


def audit(text, results, known=TABLES):
    """(problems, cells checked, cells in the tables)"""
    problems, checked, total = [], 0, 0
    found = tables_of(text)
    for where in known:
        if where not in found:
            problems.append(f"{where[0]} table {where[1] + 1}: expected, and not in the paper")
    for where, (header, body) in found.items():
        name = f"{where[0]} table {where[1] + 1}"
        for cells in body:
            total += len(cells) - 1
            label = cells[0].strip("*")
            if label not in known.get(where, {}):
                problems.append(f"{name}: row {label!r} is not checked by this script")
                continue
            stage, key = known[where][label]
            try:
                want = expected(results, where, header, label, stage, key)
            except (KeyError, OSError, ValueError) as error:
                problems.append(f"{name}: {label}: {error!r}")
                continue
            if len(want) != len(cells) - 1:
                problems.append(f"{name}: {label}: {len(cells) - 1} cells, expected {len(want)}")
                continue
            for column, cell, value in zip(header[1:], cells[1:], want):
                checked += 1
                if cell.strip("*") != value:
                    problems.append(f"{name}: {label}, {column}: paper {cell!r}, files {value!r}")
        for label in known.get(where, {}):
            if label not in [cells[0].strip("*") for cells in body]:
                problems.append(f"{name}: row {label!r} is missing from the paper")
    return problems, checked, total


def main():
    problems, checked, total = audit((ROOT / "docs" / "whitepaper.md").read_text(), Results())
    for problem in problems:
        print("FAIL", problem)
    print(f"{checked} of {total} cells checked, {len(problems)} problems")
    sys.exit(1 if problems or checked != total else 0)


if __name__ == "__main__":
    main()
