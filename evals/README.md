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

## Scoring a fine-tuned model

A model fine-tuned on chat data expects the chat template, not `Question: ...\nAnswer:`, so the
plain format understates it. Add `--format chat`, and `--generate 32` to also score the answers
the model writes itself:

```bash
loopmind bench --checkpoint runs/sft --bench-dir data/bench-quick --loops 4 \
  --format chat --generate 32 --out runs/bench/quick-sft-chat.json
```

With `--format chat` the question becomes one user turn, without `Question: ` and `\nAnswer:`,
and each choice is scored as the assistant's text, without its leading space:

```text
<|bos|><|im_start|><|user|>
What is the capital of France?<|im_end|>
<|im_start|><|assistant|>
Paris
```

`acc` and `acc_norm` are computed as before, over the choice's tokens only, and chance is still
25%. `--format plain` is the default and is the right format for a pretrained model.

`acc` shows which of four short answers the model finds most likely. It does not show what the
model says when asked. With `--generate N` the model also answers each question: greedy
decoding with a repetition penalty of 1.1, for at most N new tokens. In chat format the answer
ends early at `<|im_end|>` or `<|eos|>`, as in `loopmind chat`. In plain format it ends early at
a newline or `<|eos|>`. For each loop count the report then adds:

| Number | Meaning |
| --- | --- |
| `said` | The share of answers that contain the correct choice's text, with no other choice's text before it |
| `said_and_stopped` | The share that do that and also ended on a stop token. Prefer this number: an answer that runs to the limit has more chances to name a choice in passing |
| `stopped` | The share of answers that ended on a stop token before N tokens. The rest were cut off at N |
| `repeated` | The share of answers in which some run of four tokens occurs twice, a sign that the model is looping |
| `mean_tokens` | The mean length of an answer in tokens |

`said` is a text match, not a judgment:

- It ignores case and matches whole words, so `cat` is not found in `cats`. A choice that is a
  number must stand as a whole number: `15` is found in `= 15` and in `15.`, and not in `150` or
  `1.15`.
- It does not know that `seven` means `7`.
- "Not Rome but Paris" counts as wrong, because a wrong choice comes first.
- An answer that repeats the question can name a wrong choice by doing so. Three items have a
  wrong choice in the question ("Which season comes after winter?").
- It has no chance level. A model that never names a choice scores 0, so do not compare `said`
  with 25%.

The JSON report keeps up to 20 answers for each task and loop count, spread evenly over the
items, in `tasks.<task>.r<N>.generated.samples`. Each has the question, the correct choice, the
answer, and a verdict: `correct`, `wrong` (another choice came first), or `neither` (no choice
was named). Read them before you trust the number. The Markdown report puts these numbers in a
second table.
