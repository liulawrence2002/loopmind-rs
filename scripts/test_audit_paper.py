#!/usr/bin/env python3
"""Tests of scripts/audit_paper.py on a made-up paper and made-up results. An auditor is only
worth having if it fails, so most of these check that it does.

    python3 scripts/test_audit_paper.py
"""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("audit", Path(__file__).with_name("audit_paper.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Fake(audit.Results):
    def losses(self, stage):
        return {"a": {"r1": 4.5, "r4": 4.2}, "b": {"r1": 4.1384}}[stage]

    def task(self, stage, task):
        return {"a": {"r1": 54.0, "r4": 55.95}, "b": {"r1": 56.04}}[stage], 50.0

    def easy(self, stage):
        if stage == "b":
            raise FileNotFoundError(stage)
        return {"r1": 30.0, "r4": 33.0}

    def speed(self, stage):
        return {"a": 11697.0, "b": 25991.0}[stage]


KNOWN = {("5.4", 0): {"Looped": ("a", "r4"), "Once": ("b", "r1")}}
PAPER = """# Title

## 4. Setup

| Looped | this table is not a result | 9.999 |

## 5. Results

### 5.4 Recipe ablations

| Model | r = 1 | r = 4 | BLiMP at r = 4 | Easy questions | Training tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Looped | 4.500 | **4.200** | 56.0% | 33.0% | 11,700 |
| Once | **4.138** | | 56.0% | | 26,000 |

## 6. Limitations
"""


def run(paper=PAPER, known=KNOWN):
    return audit.audit(paper, Fake(), known)


def test_a_correct_paper_passes_with_every_cell_checked():
    assert run() == ([], 10, 10), run()


def test_changing_any_cell_fails():
    start = PAPER.index("| Looped | 4.500")
    for line in PAPER[start:PAPER.index("## 6.")].strip().splitlines():
        cells = line.strip("|").split("|")
        for index in range(1, len(cells)):
            changed = list(cells)
            changed[index] = " 1.234 "
            problems, _, _ = run(PAPER.replace(line, "|" + "|".join(changed) + "|"))
            assert problems, f"cell {index} of {line!r} was changed and not caught"


def test_a_row_or_table_it_does_not_know_fails_and_is_not_counted_as_checked():
    problems, checked, total = run(PAPER.replace("| Once |", "| Once more |"))
    assert len(problems) == 2 and checked < total, (problems, checked, total)
    extra = PAPER.replace("## 6.", "### 5.5 More\n\n| M | r = 1 |\n| --- | --- |\n| Looped | 4.500 |\n\n## 6.")
    problems, checked, total = run(extra)
    assert problems and checked < total


def test_a_missing_row_table_or_result_file_fails():
    assert run("\n".join(x for x in PAPER.splitlines() if not x.startswith("| Once")))[0]
    assert run(PAPER.replace("### 5.4", "### 5.9"))[0]
    assert run(known={("5.4", 0): {"Looped": ("gone", "r4"), "Once": ("b", "r1")}})[0]


def test_a_row_of_the_same_name_in_another_section_is_not_used():
    # The earlier throwaway audit took the first row with the right label, in any table.
    assert ("4", 0) not in audit.tables_of(PAPER) and len(audit.tables_of(PAPER)) == 1


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"{len(tests)} tests passed")
