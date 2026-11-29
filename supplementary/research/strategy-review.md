# Strategy review: the next two to three days of compute

*Independent review, 2026-11-28 22:35, before the four ablations finished. **(J)** marks my judgment; the rest is from the project's logs, code, and research notes. Option names are the working tree's config keys.*

## 1. Diagnosis

The looped model is 0.062 nats behind its no-loop twin (4.200 against 4.138). Causes, best supported first:

**1. The state grows under plain re-injection.**
- For: the state-norm run, still training, leads the default at the same step by 0.037 at `r = 4` at step 700 (4.567 against 4.604) and by 0.099 at `r = 32`. That is 60% of the gap to the no-loop model at that step; the lead was 0.01 at step 500.
- Against: these are 64-sequence readings of an unfinished run, and Huginn says addition is fine at small scale.
- Changes my mind: a final gain under 0.02.

**2. The loop is trained to be stopped anywhere, and pays for it at every depth (J).**
- For: loss worsens as the loop count grows and spreads: 4.138 at mean 1, 4.200 at mean 4, 4.257 at mean 8. The looped model's single pass (4.321) is 0.18 worse than the one-pass model, more than the 0.12 its extra passes win back. MoEUT, Lee et al., SMELT, and Ouro all train a fixed count.
- Against: Parcae and Huginn train random counts successfully, above 100M parameters.
- Changes my mind: tonight's fixed-4 run. At or below 4.15 confirms it; at or above 4.19 rules it out.

**3. Hard top-2 routing inside a loop.** The active feed-forward path is 256 wide against 768 in the dense layers, and one routing flip swaps up to half of it.
- For: gradient predictions correlate 0.21 with measured effects in the looped model, against 0.74 without the loop. No published looped mixture is this sparse.
- Against: the unshared 10-layer model also makes eight hard routing decisions per token and trains well (3.991).
- Changes my mind: wider routing helping the looped model and its twin equally. Routing is then a general weakness, and still worth fixing.

**A caution on the instrument.** A 50M run is 1,526 updates. Halving the learning rate cost 0.46 nats, seven times the gap under study, and the winning rate sits on the edge of a two-point search run on the looped model only. So the 50M ranking rewards fast early learning. The loop's contribution (`r = 1` minus `r = 4`) grew from 0.01 at step 200 to 0.12 at step 1,200 and may still be arriving.

**Errors and unsupported claims**
- The notes say the loop "normally wins" at equal parameters. The cited wins are at 60M parameters or more, mostly a deep stack looped twice. None resembles two layers looped four times at 5 tokens per parameter.
- The balance loss is summed over passes, not averaged (logged 0.080 looped, 0.021 no-loop), so the twins are not treated alike. Average it.
- The rules use a 0.02 threshold, but the seed spread is measured last.
- Every model trains one sequence at a time, and the GPU reads 23% busy. A fixed loop count removes the reason.

## 2. The 50M-token search

**First, a ten-minute probe (J).** With `fixed_loops = true`, time 30 steps at `micro_batch` 2, 4, and 8. If memory allows, every later run gets cheaper.

**Base for every looped row:** `fixed_loops = true`, `loop_count_mean = 4.0`, `bptt_passes = 4`, `inject = "add"`, `routing = "top-k"`, 32 experts of width 128, learning rate 6e-4, seed 42. If tonight's fixed-4 run is more than 0.03 worse than 4.200, drop `fixed_loops`. If state norm ends at least 0.03 better, add `state_norm = true` to rows 1, 3, 6, and 7.

| # | Run | Changes from base | Tests | Minutes |
| --- | --- | --- | --- | ---: |
| 0 | Seed repeat | existing no-loop config, `seed = 7` | run-to-run spread | 35 |
| 1 | W8 | `experts_per_token = 8` | active width, smaller routing jumps | 80 |
| 2 | W8 twin | row 1 with `loop_count_mean = 1.0`, `loop_count_max = 1`, `bptt_passes = 1` | whether the loop now pays | 35 |
| 3 | Soft | `routing = "soft"` | fully differentiable routing | 80 |
| 4 | Plain-4 | row 1 with `inject = "none"`, `residual_scale = 0.5` | the published plain recipe | 80 |
| 5 | Plain-2 | row 4 with `loop_count_mean = 2.0`, `bptt_passes = 2` | two loops against four | 50 |
| 6 | Deep supervision | row 1 with `deep_supervision = 0.5` | a loss at an earlier pass | 90 |
| 7 | Sampled | row 1 with `routing = "sampled-top-k"`, `router_noise = 0.5` | routing noise in training | 80 |

Total: 8.8 GPU hours of training, about 9.5 with scoring. Run in this order and, if time runs short, drop from the bottom.

**Combined from the start (J).**
- Top-8 goes into rows 4 to 7. Training already evaluates all 32 experts, so it is free, and MoEUT reports that more active experts always helped.
- No injection and the 0.5 scale go together: the published recipe pairs them, and each alone is probably under the noise.

**Drop:** loop means above 4, more backprop-depth variants, route-once, expert reshapes, and the six-`r` benchmark sweep, which takes 80 minutes per looped model on tasks at chance. Score held-out loss and BLiMP at the trained `r` only. Run the dense-core control later, for the paper.

## 3. Selection rule

1. Let `d` be the gap between the two no-loop seeds. The threshold is `T = max(0.03, 2d)`.
2. A lead counts only if it holds at steps 1,000 and 1,500 and has not halved between them. This guards against fast starters.
3. Decide each factor separately:
   - **Routing.** Top-8 (row 1) replaces top-2 (tonight's fixed-4 run) if it is lower at all. Soft or sampled replaces top-8 only by `T`.
   - **Wiring.** Row 4 replaces row 1 only by `T`.
   - **Loops.** Two loops unless four is better by `T`; two is a third cheaper.
   - **Deep supervision.** Adopt by `T`, or if it is within `T/2` at `r = 4` and at least 0.05 better at `r = 1` and 2.
4. **Spend the extra run.** If the chosen settings were never run together, run that combination (80 minutes) and its twin (35). Keep it if it is within 0.01 of the best single run; otherwise use the best single run.
5. If no looped variant beats its twin, take the best looped one anyway, with two loops.

## 4. The long run

About 23.5 hours of the 24 to 30, in this order:

1. **The winner's no-loop twin, 500M tokens: 5.5 hours.** First, because it rehearses the routing mode and learning rate over 15,259 steps before the 12-hour commitment, and gives a reference curve.
2. **The looped winner, 500M tokens: 12 hours** (8 with two loops).
3. **Fine-tune both: 2.5 hours. Evaluate: 1.5 hours** (J, estimates).
4. **Seed 7 of the winning 50M pair: 2 hours.**

Keep the rest as slack: this laptop has already lost time to a CUDA failure.

Not chosen (J): one billion tokens (not built); a second 500M seed (12 hours for one error bar); a 30M model (its 0.15 gain is real, but the brief is 10M).

## 5. Fine-tuning and evaluation for quick questions

**Recipe (J).** Fine-tuning teaches format, not facts.
- Build 100K to 200K short pairs from text the model has read: "What is X?" answered by a Simple English Wikipedia lead sentence, plus templated arithmetic.
- Mix 60% short pairs (answers of 32 tokens or fewer) with 40% existing chat rows with answers of 128 tokens or fewer.
- Weight each row equally. The current loss is a token mean, so long answers dominate.
- Train at the pretraining loop count. Decode greedily, at most 32 new tokens, repetition penalty 1.1.

**Measure**
- The multiple-choice test by log-likelihood, before and after fine-tuning, on 500 or more items (within 4 points).
- Exact match on generated answers to the same questions.
- Accuracy by how often the answer appears with its subject in the 500M mix (0, 1–9, 10–99, 100+).
- The share of answers that stop within 32 tokens, and the share that repeat a 4-gram.

## 6. Risks

| Risk | Cheapest early signal |
| --- | --- |
| The 50M ranking does not carry to 500M | The looped run against its twin at steps 1,500 and 3,000, 2.4 hours in. More than 0.10 behind: stop and inspect state norms and expert shares. |
| The winner is noise | Row 0, and seed 7 of the winning pair |
| Soft or wide routing leaves a uniform router: experts in name only | Per-expert shares and router entropy by step 300; the soft model scored with top-8 at inference |
| A 10M model cannot answer simple questions | The multiple-choice test on existing checkpoints, before the long run ends |

## 7. What I would not do

- **Gradient-free training.** The notes' own evidence is 180 times the GPU-hours for pretraining.
- **Chase the test-time dial.** No model here gains past its training count, and the notes say to expect that.
- **Learned halting, a Huginn-style adapter, or ReLU routing.** Each is a new mechanism with no small-scale evidence.
- **Retune the learning rate at 50M tokens.** The best rate at 1,526 steps is not the best at 15,259.
- **Pick the long-run configuration from benchmark means.** They are at chance.
