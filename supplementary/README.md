# Supplementary: research notes and starter code

Material that supports the main work but is not part of the model or the whitepaper pipeline: what the literature says about training modes and ways to change a model's behavior, and code for trying those ideas on a LoopMind checkpoint.

For the project's own measurements, see [docs/weight-study.md](../docs/weight-study.md) and [docs/es-notes.md](../docs/es-notes.md). For everything else, [docs/README.md](../docs/README.md).

## Research notes

Three literature reviews, written on 2026-11-28 by research agents that opened the sources. Each cites its sources by URL, marks what it could not verify, and ends every method with an "Applies here?" paragraph for this model. They are reviews, not results: nothing in them was run here.

| File | Question | Main takeaways |
| --- | --- | --- |
| [research/looped-moe-training.md](research/looped-moe-training.md) | What do the papers this design follows actually say, and what makes looped and mixture-of-experts models train well? | A fact-check of nine claims the project's docs made (most confirmed, three corrected). The looped model losing to its unlooped twin is abnormal against published results, which points at this configuration: 2 active experts where the source uses 12 to 24, and training choices the sources did not make. Eight candidate changes, in priority order. |
| [research/training-modes.md](research/training-modes.md) | How can a model with a hard routing decision be trained, with or without gradients? | The EGGROLL recipe from the paper's appendices and code. Its million-member pretraining run cost about 180 times backpropagation. The top suggestions keep backpropagation and remove the discontinuity: a continuous router gate, or a stand-in output for unpicked experts. Evolution is best aimed at the 16,384 router weights. |
| [research/alignment-algorithms.md](research/alignment-algorithms.md) | What methods exist for changing a model's behavior on purpose, and which can be built with weights, gradients, and logits alone? | Nine families, from model editing to unlearning. Five are implementable now and ranked. Activation steering and the well-known fact-editing methods need access to hidden states, which this project lacks. No published result was found for any of them near 10M parameters. |

## Starter code: `lab/`

[lab/](lab/) is the `loopmind-lab` crate: a workbench for trying a new kind of weight edit or gradient-free training step and measuring it the same way as every other. Its [README](lab/README.md) has the details.

```bash
CARGO_TARGET_DIR=target-study cargo build --release -p loopmind-lab
./target-study/release/loopmind-lab list
./target-study/release/loopmind-lab run --checkpoint runs/wp-noloop --loops 1 \
  --algorithm gradient,anchored,projected --rounds 6 --out runs/study/lab-noloop.json
```

| Algorithm | Kind | Idea |
| --- | --- | --- |
| `gradient` | edit | Step along the gradient that fixes wrong answers. The baseline. |
| `anchored` | edit | That step, minus a pull back toward the original weights where other behavior is sensitive. |
| `projected` | edit | That step, with the part that would hurt other behavior removed. |
| `low-rank` | edit | That step, cut to a few directions per matrix. |
| `quantized` | edit | Any step, then snapped onto an n-bit grid. |
| `evolution` | no gradient | Score mirrored pairs of low-rank random changes; move toward the better ones. |
| `zeroth-order` | no gradient | The same with full-rank random changes. |
| `hybrid` | both | Gradient after the last router, evolution on the routers. |
| `apply-delta` | combine | Save an edit, then scale, negate, or add edits. |
| `guided` | decoding | Steer by contrasting two prompts' scores; no weight change. |

Every run reports the same things: edited items, unseen items of the same kind, unrelated items, held-out loss, routing decisions changed, predicted against measured gain, and how far sampled text moved.

These are starters: short, readable first versions, checked to run and to pass unit tests, not tuned. The lab README lists what cannot be done yet without changes inside the model (activation steering, frozen routing, deep supervision, soft routing, batched evolution on the GPU).

## How the pieces fit

```mermaid
flowchart LR
    R["research/<br/>what could be tried"] --> L["lab/<br/>starter implementations"]
    L --> S["runs/study/<br/>measured results"]
    S --> D["docs/weight-study.md<br/>docs/es-notes.md"]
    D -->|"new questions"| R
    M["crates/loopmind-model<br/>read and write weights,<br/>gradients, logits, routing"] --> L
    T["crates/loopmind-train/study.rs<br/>items, measurements, sampling"] --> L
```

## Running experiments beside training

Everything here runs on the CPU. To run several experiments without overloading the machine while the GPU trains:

```bash
scripts/jobs.sh add lab-noloop -- ./target-study/release/loopmind-lab run \
  --checkpoint runs/wp-noloop --loops 1 --algorithm gradient,anchored,projected \
  --rounds 6 --out runs/study/lab-noloop.json
scripts/jobs.sh work 2          # two at a time
scripts/status.py               # what is running, and the newest reports
```
