# loopmind-lab

Starter code for trying weight-editing ("alignment") algorithms and gradient-free training modes on a LoopMind checkpoint, and comparing them under one set of measurements.

It is built on the weight study ([docs/weight-study.md](../../docs/weight-study.md)). The study asks what an edit does. The lab makes it cheap to try a new *kind* of edit: an algorithm is one struct with one method, and everything else (loading, the test items, the measurements, the report) is shared.

Everything here runs on the CPU, so it can run beside a GPU training job.

## Quick start

Run from the repository root.

```bash
# Build into target-study/, so a training run's binary in target/ is left alone.
CARGO_TARGET_DIR=target-study cargo build --release -p loopmind-lab

# What is available.
./target-study/release/loopmind-lab list

# Compare three algorithms on the no-loop 50M model, six rounds each.
./target-study/release/loopmind-lab run \
  --checkpoint runs/wp-noloop --loops 1 \
  --algorithm gradient,anchored,projected \
  --rounds 6 --out runs/study/lab-noloop.json
```

Each algorithm starts from the unedited weights. The report is `runs/study/lab-noloop.json` with a Markdown copy next to it, in the same format as `loopmind study-tune`, so lab runs and study runs can be read side by side.

The defaults match the weight study: the answers are BLiMP sentence pairs, the edit targets the groups whose name contains `agreement`, and each round changes the weights by 0.1% of their overall size. `--help` on any subcommand lists every option.

## What a run measures

The task is always the same: make the model prefer the correct answer on the **edited items**. After every round the workbench reports:

| Measure | What it tells you |
| --- | --- |
| Edited items right | Whether the edit worked on the examples it was computed from. Easy to reach; proves little alone. |
| Unseen items, same groups | Whether the fix generalized or was memorized. |
| Other groups | Whether unrelated answers moved. |
| Held-out loss | What the edit cost in general language ability. |
| Routing decisions changed | How many top-2 expert choices differ from the unedited model. |
| Predicted and measured gain | What a first-order view said the step would do, and what it did. A large gap means the edit did something its method did not intend. |
| Sampling drift | After the last round: how far sampled text has moved from the unedited model, under shared random noise. |

## The algorithms

### Editing with the gradient

| Name | What it does | Main settings |
| --- | --- | --- |
| `gradient` | Steps along the gradient that fixes wrong answers. The baseline, and the same math as `study-tune`. | `--scope` |
| `anchored` | The gradient step, minus a pull back toward the unedited weights. The pull is strongest on weights a *keep set* (other answers and held-out text) is sensitive to. After elastic weight consolidation (Kirkpatrick et al., 2017). | `--anchor-strength`, `--keep-items`, `--keep-texts` |
| `projected` | The gradient step with any part that points against the keep set's own gradient removed, so the step does not hurt the keep set to first order. After gradient surgery (Yu et al., 2020). | `--per-tensor`, `--keep-items`, `--keep-texts` |
| `low-rank` | The gradient step with each matrix's update cut to its few strongest directions: the shape of a LoRA update (Hu et al., 2022). | `--rank` |
| `quantized` | Another algorithm's step, with the weights then snapped back onto an n-bit grid. For editing models that live in few bits. | `--bits`, `--inner` |

### Without a gradient

| Name | What it does | Main settings |
| --- | --- | --- |
| `evolution` | Scores mirrored pairs of low-rank random changes and moves toward the better ones. After EGGROLL (Sarkar et al., 2025); see [docs/es-notes.md](../../docs/es-notes.md). | `--pairs`, `--sigma`, `--noise-rank` |
| `zeroth-order` | The same estimator with full-rank random changes: SPSA (Spall, 1992), as used for language models by MeZO (Malladi et al., 2023). | `--pairs`, `--sigma` |
| `hybrid` | A gradient step on the weights after the last router, plus an evolution step on the routers alone. Gradient where it can be trusted, evolution where it cannot. | `--pairs`, `--router-step` |

These score copies of the model forward-only, so the choice of experts counts, which a gradient cannot see. `--threads N` scores copies on `N` engines at once (default 4). Each engine loads its own copy of the checkpoint.

`evolution` and `zeroth-order` differ only in the shape of the random change. With a handful of pairs, expect little movement outside small scopes such as `--scope routers`: each scored copy yields one number.

### Scopes

`--scope` says which weights an algorithm may change: `all`, `top-gradient` (the 1% with the largest gradient), `random` (a random 1%), `after-routing` (the default), or `routers`.

`after-routing` is the default because it is the one place an edit is predictable. The weight study found that a gradient predicts an edit's effect almost exactly when no routing decision changes, and badly when one does. In a model run once, `after-routing` is the coda and the last core layer's experts. In a looped model it is the coda only.

### Saving and combining edits

`run --save-delta DIR` saves each algorithm's final edit as `DIR/<algorithm>.delta`: the edited weights minus the unedited ones. `apply-delta` puts saved edits back, scaled and summed, and measures the result:

```bash
# Half of an edit.
./target-study/release/loopmind-lab apply-delta --checkpoint runs/wp-noloop --loops 1 \
  --deltas runs/study/deltas/gradient.delta --alphas 0.5 --out runs/study/lab-half.json

# One edit minus another.
./target-study/release/loopmind-lab apply-delta --checkpoint runs/wp-noloop --loops 1 \
  --deltas a.delta,b.delta --alphas 1,-1 --out runs/study/lab-mix.json
```

This is task arithmetic (Ilharco et al., 2023). `task_vector.rs` has the pieces: subtract, scale, negate, add, apply, save, load.

### Steering without changing weights

`guided` adds the difference between two framings of the prompt to the model's scores at every step (classifier-free guidance, Sanchez et al., 2023):

```bash
./target-study/release/loopmind-lab guided --checkpoint runs/wp-noloop --loops 1 \
  --prompt "The weather today is" \
  --positive "This is a happy story. " --negative "This is a sad story. " \
  --alpha 1.5 --out runs/study/lab-guided.json
```

It costs three forward passes per token and no training. It is here as the baseline any weight edit should be compared with: if a prefix does the job, an edit is not needed.

## Adding an algorithm

1. Write a struct and implement `Algorithm`. `step` is the only method that does work: the workbench's engine holds `bench.current()`, and you return the weights that should replace it.

   ```rust
   pub struct SignStep {
       pub scope: EditScope,
   }

   impl Algorithm for SignStep {
       fn name(&self) -> String {
           "sign-step".into()
       }

       fn scope(&self) -> EditScope {
           self.scope
       }

       fn step(&mut self, bench: &mut Workbench, _round: usize) -> Result<Vec<NamedTensor>, TrainError> {
           // The gradient that fixes wrong answers, limited to this scope.
           let (mut gradient, _) = bench.fix_gradient()?;
           bench.mask(self.scope, &mut gradient);
           // Keep only each entry's sign: every weight in scope moves by the same amount.
           // Entries outside the scope are zero and stay zero.
           for value in gradient.iter_mut().flat_map(|tensor| tensor.values.iter_mut()) {
               if *value != 0.0 {
                   *value = value.signum();
               }
           }
           // The workbench applies its step size.
           bench.stepped(&gradient)
       }
   }
   ```

2. Add a line for it in `build` and in `CATALOG`, both in `src/algorithm.rs`.

What the workbench gives an algorithm:

| Call | Returns |
| --- | --- |
| `current()`, `base()` | The weights now, and the unedited weights. |
| `fix_gradient()` | The gradient that fixes the edited items' wrong answers, and their margins. |
| `plain_gradient()` | The gradient of the edited items' mean margin. |
| `other_gradient(n)`, `text_gradient(n, tokens)` | Gradients that help the keep set: other answers, and held-out text. |
| `keep_fisher(items, texts, tokens)` | How sensitive the keep set is to each weight. |
| `fitness_of(lists)` | The edit objective for each weight list, scored in parallel. No gradient. |
| `mask(scope, &mut g)`, `in_scope(scope)` | Limit a gradient to a scope, or list the tensors in it. |
| `stepped(&direction)` | The current weights moved along a direction by the configured step. |

`tensors.rs` has the arithmetic: add, subtract, norms, projection, low-rank truncation, and the n-bit grid.

## Needs a hook in the model

These are worth trying and cannot be done from outside the model. Each needs a small change in `crates/loopmind-model` first.

| Idea | The hook it needs |
| --- | --- |
| **Activation steering** (add a direction to the hidden state at inference) | A way to read the state after a chosen layer or loop pass, and to add a vector to it there. |
| **Frozen routing** (edit with the expert choices held fixed) | A forward pass that returns each layer's and pass's routing choices, and one that takes them as given. `forward_train_at` already accepts forced routes, but one set for every layer and pass. |
| **Deep supervision** (train on a prediction after every loop pass) | Logits from every pass, not only the last. |
| **Soft routing** (a smooth mixture of experts, sharpened over training) | A temperature on the router's top-k choice, or a straight-through estimator for it. |
| **Batched evolution on the GPU** (EGGROLL's actual speedup) | Per-copy low-rank terms inside each linear layer, so a population is one batch. |

## Limits

- **Starters, not tuned methods.** Each algorithm is a short, readable version of its idea. Where a paper leaves a choice open, or was written for a different setting, the doc comment says which choices are this project's.
- **One kind of behavior.** Preference between two sentences. Nothing here has been tried on question answering.
- **Small samples.** With a few hundred items per split, accuracy differences under several points are noise. Compare predicted and measured gain, held-out loss, and routing before comparing accuracy.
- **CPU scale.** The gradient-free algorithms build each copy's weights in full. That is fine for a 10M-parameter model and tens of copies, and nothing more.

## Layout

| File | What is in it |
| --- | --- |
| `src/workbench.rs` | The checkpoint, items, gradients, parallel scoring, and measurements. |
| `src/algorithm.rs` | The `Algorithm` trait, the runner, the registry, the report. |
| `src/edits.rs` | `gradient`, `anchored`, `projected`, `low-rank`, `quantized`. |
| `src/gradient_free.rs` | `evolution`, `zeroth-order`, `hybrid`. |
| `src/task_vector.rs` | Saving and combining edits. |
| `src/guided.rs` | Steering at decoding time. |
| `src/tensors.rs` | Arithmetic on weight lists. |
| `src/main.rs` | The command line. |
