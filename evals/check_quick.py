#!/usr/bin/env python3
"""Validate evals/quick.jsonl. Standard library only.

    python3 evals/check_quick.py [path/to/quick.jsonl]

Exits 0 when the file is well formed, 1 with one line per problem otherwise.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

CATEGORIES = [
    "capitals",
    "science",
    "animals",
    "everyday",
    "arithmetic",
    "words",
    "time",
    "comparisons",
]
PER_CATEGORY = 50
TOTAL = PER_CATEGORY * len(CATEGORIES)
KEYS = ["id", "task", "context", "choices", "label"]
ID_PATTERN = re.compile(r"quick-(%s)-(\d{3})" % "|".join(CATEGORIES))
CONTEXT_PATTERN = re.compile(r"Question: (\S[^\n]*\?)\nAnswer:")
ARITHMETIC_PATTERN = re.compile(r"What is (\d+) ([+\-x*×]) (\d+)\?")
POSITION_RANGE = (22.0, 28.0)  # percent of items, for each answer position
LENGTH_TOLERANCE = 0.15  # correct vs incorrect mean length, relative
MAX_QUESTION_WORDS = 15
MAX_ERRORS_SHOWN = 60


def unique_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key in object")
    return dict(pairs)


def check_item(item, where, errors):
    """Checks on one item. Returns (category, question) when the item is usable, else None."""
    if not isinstance(item, dict):
        errors.append(f"{where}: not a JSON object")
        return None
    if sorted(item) != sorted(KEYS):
        errors.append(f"{where}: keys are {sorted(item)}, expected exactly {sorted(KEYS)}")
        return None

    ok = True
    ident, task, context, choices, label = (item[key] for key in KEYS)

    category = None
    match = ID_PATTERN.fullmatch(ident) if isinstance(ident, str) else None
    if match:
        category = match.group(1)
    else:
        errors.append(f"{where}: id {ident!r} does not match quick-<category>-<3 digits>")
        ok = False

    if task != "quick":
        errors.append(f"{where}: task is {task!r}, expected 'quick'")
        ok = False

    question = None
    match = CONTEXT_PATTERN.fullmatch(context) if isinstance(context, str) else None
    if match:
        question = match.group(1)
        if question != question.strip() or "  " in question:
            errors.append(f"{where}: question has stray whitespace: {question!r}")
            ok = False
    else:
        errors.append(f"{where}: context {context!r} is not 'Question: <question>?\\nAnswer:'")
        ok = False

    if not (isinstance(choices, list) and len(choices) == 4 and all(isinstance(c, str) for c in choices)):
        errors.append(f"{where}: choices must be a list of exactly 4 strings")
        return None
    for choice in choices:
        if len(choice) < 2 or choice[0] != " " or choice[1].isspace():
            errors.append(f"{where}: choice {choice!r} must start with exactly one space")
            ok = False
        if choice != choice.rstrip() or "\n" in choice:
            errors.append(f"{where}: choice {choice!r} has trailing whitespace or a newline")
            ok = False
        if choice.rstrip().endswith("."):
            errors.append(f"{where}: choice {choice!r} ends with a period")
            ok = False
    folded = [choice.strip().lower() for choice in choices]
    if len(set(folded)) != 4:
        errors.append(f"{where}: repeated choice in {choices}")
        ok = False

    if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label <= 3:
        errors.append(f"{where}: label {label!r} is not an integer from 0 to 3")
        return None
    if not ok or question is None or category is None:
        return None

    answer = choices[label].strip()
    if re.search(r"(?<!\w)" + re.escape(answer.lower()) + r"(?!\w)", question.lower()):
        errors.append(f"{where}: the correct answer {answer!r} appears in the question {question!r}")

    if category == "arithmetic":
        match = ARITHMETIC_PATTERN.fullmatch(question)
        if not match:
            errors.append(f"{where}: arithmetic question {question!r} is not 'What is A op B?'")
        elif not all(re.fullmatch(r"\d+", choice.strip()) for choice in choices):
            errors.append(f"{where}: arithmetic choices must all be digits: {choices}")
        else:
            a, op, b = int(match.group(1)), match.group(2), int(match.group(3))
            expected = a + b if op == "+" else a - b if op == "-" else a * b
            if int(answer) != expected:
                errors.append(f"{where}: {a} {op} {b} = {expected}, but the labeled choice is {answer}")

    return category, question


def periodic(labels):
    """The shortest period up to 8 that the label sequence repeats with, or 0."""
    for period in range(1, 9):
        if len(labels) > period and all(labels[i] == labels[i + period] for i in range(len(labels) - period)):
            return period
    return 0


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "quick.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        print(f"FAIL: cannot read {path}: {error}")
        return 1

    errors, warnings = [], []
    ids, contexts = {}, {}
    per_category = Counter()
    labels = []
    correct_lengths, incorrect_lengths = [], []
    correct_longest = correct_shortest = 0

    for number, line in enumerate(lines, 1):
        where = f"line {number}"
        if not line.strip():
            errors.append(f"{where}: blank line")
            continue
        try:
            item = json.loads(line, object_pairs_hook=unique_keys)
        except ValueError as error:
            errors.append(f"{where}: invalid JSON ({error})")
            continue

        if isinstance(item, dict) and isinstance(item.get("id"), str):
            where = f"line {number} ({item['id']})"
            if item["id"] in ids:
                errors.append(f"{where}: duplicate id, first seen on line {ids[item['id']]}")
            ids.setdefault(item["id"], number)
        if isinstance(item, dict) and isinstance(item.get("context"), str):
            key = " ".join(item["context"].lower().split())
            if key in contexts:
                errors.append(f"{where}: duplicate context, first seen on line {contexts[key]}")
            contexts.setdefault(key, number)

        checked = check_item(item, where, errors)
        if checked is None:
            continue
        category, question = checked
        per_category[category] += 1
        label, choices = item["label"], item["choices"]
        labels.append(label)
        lengths = [len(choice.strip()) for choice in choices]
        correct_lengths.append(lengths[label])
        incorrect_lengths.extend(length for index, length in enumerate(lengths) if index != label)
        others = [length for index, length in enumerate(lengths) if index != label]
        correct_longest += lengths[label] > max(others)
        correct_shortest += lengths[label] < min(others)
        words = len(question.split())
        if words > MAX_QUESTION_WORDS:
            warnings.append(f"{where}: question has {words} words (over {MAX_QUESTION_WORDS})")

    if len(lines) != TOTAL:
        errors.append(f"file has {len(lines)} lines, expected {TOTAL}")
    for category in CATEGORIES:
        if per_category[category] != PER_CATEGORY:
            errors.append(f"category {category}: {per_category[category]} valid items, expected {PER_CATEGORY}")
    for category in CATEGORIES:
        numbers = sorted(int(i.rsplit("-", 1)[1]) for i in ids if ID_PATTERN.fullmatch(i) and i.split("-")[1] == category)
        if numbers and numbers != list(range(1, len(numbers) + 1)):
            warnings.append(f"category {category}: id numbers are not 001..{len(numbers):03d} without gaps")

    print(f"file: {path}")
    print(f"items: {len(labels)} valid of {len(lines)} lines")
    print("per category:")
    for category in CATEGORIES:
        print(f"  {category:<12} {per_category[category]}")

    position = Counter(labels)
    print("correct-answer position:")
    for index in range(4):
        share = 100.0 * position[index] / len(labels) if labels else 0.0
        print(f"  position {index}: {position[index]:>3}  {share:5.1f}%")
        if labels and not POSITION_RANGE[0] <= share <= POSITION_RANGE[1]:
            errors.append(
                f"position {index} holds the correct answer for {share:.1f}% of items, "
                f"outside {POSITION_RANGE[0]:.0f}-{POSITION_RANGE[1]:.0f}%"
            )
    period = periodic(labels)
    if period:
        errors.append(f"labels repeat with period {period}; shuffle the answer positions")

    if correct_lengths and incorrect_lengths:
        mean_correct = sum(correct_lengths) / len(correct_lengths)
        mean_incorrect = sum(incorrect_lengths) / len(incorrect_lengths)
        difference = (mean_correct - mean_incorrect) / mean_incorrect
        print("mean choice length in characters (without the leading space):")
        print(f"  correct   {mean_correct:.2f}")
        print(f"  incorrect {mean_incorrect:.2f}")
        print(f"  correct is {difference:+.1%} relative to incorrect")
        print(
            f"  correct is the single longest choice in {100.0 * correct_longest / len(labels):.1f}% of items, "
            f"the single shortest in {100.0 * correct_shortest / len(labels):.1f}%"
        )
        if abs(difference) > LENGTH_TOLERANCE:
            warnings.append(
                f"mean length of correct choices differs from incorrect by {difference:+.1%} "
                f"(over {LENGTH_TOLERANCE:.0%}); length may give answers away"
            )

    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        print(f"FAIL: {len(errors)} problem(s)")
        for error in errors[:MAX_ERRORS_SHOWN]:
            print(f"  {error}")
        if len(errors) > MAX_ERRORS_SHOWN:
            print(f"  ... and {len(errors) - MAX_ERRORS_SHOWN} more")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
