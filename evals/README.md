# quick: an easy multiple-choice benchmark

`quick.jsonl` holds 400 very easy four-choice questions, the kind of fact a young child or a
simple-English encyclopedia states: "What is the capital of France?", "What is a baby dog
called?", "What is 3 + 4?".

It exists because the standard benchmarks in `data/bench` (ARC, OpenBookQA, HellaSwag and the
rest) are too hard for a 10-million-parameter model, which scores at chance on them and so
shows no difference between one checkpoint and the next. This set is meant to sit in the range
where such a model can move.

It measures recall of very common facts. It does not measure reasoning.

The items were written by an AI model and reviewed by the same model, not by a person. Treat a
surprising result on a single item as a possible flaw in the item.

## Format

One JSON object per line, in the same shape as the files in `data/bench`:

```json
{"id": "quick-capitals-001", "task": "quick", "context": "Question: What is the capital of France?\nAnswer:", "choices": [" Rome", " Madrid", " Paris", " London"], "label": 2}
```

- `context` is always `Question: <question>\nAnswer:`.
- `choices` has four answers, each starting with one space and with no trailing period. The
  four are the same kind of thing and close in length, so length gives little away.
- `label` is the index (0 to 3) of the correct choice. Each position is correct for exactly a
  quarter of the items, in an order shuffled with a fixed seed.

A model is scored by which choice it gives the highest probability after the context. Chance is
25%.

## Categories

50 items each:

| Category | Contents |
| --- | --- |
| `capitals` | Capitals of well-known countries, and which country a famous city is in |
| `science` | Planets, the body, states of matter, weather, simple tools |
| `animals` | Baby animals, what animals eat, make, and look like |
| `everyday` | Colors of common things, what objects are for, places and jobs |
| `arithmetic` | Small sums, differences, and products, written "What is 3 + 4?" (`x` for times) |
| `words` | Opposites, synonyms, irregular plurals, which word belongs to a category |
| `time` | Days, months, seasons, units of time |
| `comparisons` | "Which of these is the biggest?", "Which of these is a fruit?" |

In `comparisons` and part of `words` the question says "which of these" but the model never
sees the options side by side; each one is scored on its own after the question.

## Checking the file

```sh
python3 evals/check_quick.py
```

This checks the structure of every line, the counts, the balance of answer positions, and the
arithmetic, and prints the mean length of correct and incorrect choices. It exits non-zero on
any failure. It needs only the Python standard library.

## Running it

`loopmind bench` reads task files from a directory that git ignores. Keep this set in its own
directory, apart from the eight standard tasks in `data/bench`, so their mean stays comparable
from one report to the next:

```bash
mkdir -p data/bench-quick && cp evals/quick.jsonl data/bench-quick/quick.jsonl
loopmind bench --checkpoint runs/wp-noloop --bench-dir data/bench-quick --loops 1 \
  --out runs/bench/quick-wp-noloop.json
```

The report gives `acc` (highest summed log-probability) and `acc_norm` (the same divided by the
choice's length in bytes). The choices are near-equal in length, so the two should be close.
