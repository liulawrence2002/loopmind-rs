# Weight study: which weights carry an answer, and what changing them does

*First iteration, 2026-11-28. Results are for two 10M-parameter models trained on 50M tokens. More runs are queued and this page will be updated.*

This is groundwork for alignment tuning of small models: changing what a model does by changing its weights directly, on purpose, and knowing what else moved. Before that can be done responsibly, four things have to be measurable:

1. **Which weights carry a behavior.**
2. **How predictable an edit is.** If you nudge a weight, does the model change the way the math says it will?
3. **What an edit breaks.** Other answers, general language ability.
4. **How a weight change shows up in sampled text.** A language model writes by drawing each next token at random from a probability distribution, so "what the model says" depends on the weights and on the random draws together.

The study builds tools for all four and runs them on LoopMind checkpoints. It runs on the CPU, alongside GPU training.

## The headline results

For the first model studied (the 10M-parameter no-loop comparison model after 50M tokens):

- **Expert routing makes the model discontinuous in its weights.** The router's choice of 2 experts out of 32 is a hard decision. When a weight change leaves every routing decision alone, a gradient predicts the effect on each answer almost perfectly. When a routing decision flips, the prediction is off by 100 to 300 times as much. A 1% change to the first layer flips at least one routing decision in every item tested.
- **So where you edit decides how predictable the edit is.** Weights after the last router can be edited with exact foresight. Weights before it cannot. With small enough steps the damage is the same either way; and the routers themselves should not be steered by gradient at all.
- **The same random seed does not give the same text after a tiny weight change.** Rounding the weights to 8 bits moves the model's next-token probabilities by 1.7%, but the standard sampler then picks a different token 25% of the time. A different sampling method agrees 98% of the time.
- **Precision is cheap; signs and exponents are not.** Half of each weight's mantissa bits can be dropped with no measurable effect. Keeping only the signs destroys the model. One flipped exponent bit in about ten weights does serious damage.
- **Small weights matter little, but not nothing.** The smallest 10% of weights can be zeroed almost for free. Zeroing a random 10% is ruinous.

Each is set out below with its numbers.

## Setup

**The model.** `runs/wp-noloop`: LoopMind's layers run once, 9.9M parameters, trained on 50M tokens ([whitepaper.md](whitepaper.md)). It is the best 10M model so far. The looped model is being run through the same study.

**The answers.** 670 items from BLiMP, a benchmark of sentence pairs that differ in one grammatical point, ten from each of its 67 categories:

> *Raymond is selling this sketch.* (correct) — *Raymond is selling this sketches.* (incorrect)

For each item, the **margin** is the model's log-probability of the correct sentence minus that of the incorrect one. The model is "right" when the margin is positive. This model is right on 53.7% of the 670: barely above chance overall, but far from random category by category (100% on four categories, 0% on four others).

**A caution.** This model is weak. It is a good subject for building and checking the tools, because it is small enough to measure everything. Conclusions about *which* weights matter should be re-checked on the stronger 500M-token models when they finish.

## 1. Which weights carry the answers

**Method.** For each item, take the gradient of its margin with respect to every one of the 9.9M weights. The product `gradient × weight` estimates how much the margin depends on that weight. Summing its absolute value over a part of the model, and averaging over items, gives that part's **importance**.

| Part of the model | Weights | Share of weights | Share of importance |
| --- | ---: | ---: | ---: |
| Prelude: feed-forward | 589,824 | 5.9% | 19.7% |
| Prelude: attention | 196,608 | 2.0% | 17.2% |
| Core layer 1: experts | 3,145,728 | 31.7% | 13.6% |
| Core layer 2: experts | 3,145,728 | 31.7% | 11.8% |
| Core layer 1: attention | 196,608 | 2.0% | 9.5% |
| Coda: feed-forward | 589,824 | 5.9% | 9.0% |
| Core layer 2: attention | 196,608 | 2.0% | 7.7% |
| Coda: attention | 196,608 | 2.0% | 4.8% |
| Normalization gains | 2,304 | 0.02% | 3.2% |
| Embedding table | 1,638,400 | 16.5% | 2.9% |
| Routers | 16,384 | 0.2% | 0.6% |

- **The first layer dominates.** The prelude is 8% of the weights and 37% of the importance.
- **The experts are the opposite.** They are 63% of the weights and 25% of the importance. No single expert matters much: the most important of the 64 holds 1.1%, and five hold under 0.1%.
- **Normalization gains are the most sensitive weights by far**: 0.02% of the weights, 3.2% of the importance.
- **Importance is spread out, not sparse.** Half of it sits in 5.9% of the weights, but reaching 90% takes 35% of them, and 99% takes 68%. There is no small set of weights that "is" the behavior.

**Small weights.** Ranking the weight matrices' entries by absolute size:

| Weights, by size | Share of importance |
| --- | ---: |
| Smallest 10% | 1.2% |
| Next 15% | 6.2% |
| 25th–50th percentile | 22.2% |
| 50th–75th | 36.3% |
| 75th–90th | 22.8% |
| 90th–99th | 10.5% |
| Largest 1% | 0.9% |

The smallest tenth carries about a tenth of its fair share. The largest 1% carries less than its share too: the weights that matter most are the middle-to-large ones.

## 2. How predictable an edit is

A gradient is a statement about small, smooth changes. To check it, each part's weights were shrunk by 1%, and each item's measured change in margin was compared with the gradient's prediction.

The check split cleanly in two, and the dividing line is routing.

| Part shrunk by 1% | Items with a routing change | Prediction error, routing unchanged | Prediction error, routing changed |
| --- | ---: | ---: | ---: |
| Prelude: feed-forward | 100% | – | 0.343 |
| Core layer 1: attention | 100% | – | 0.387 |
| Prelude: attention | 80% | 0.0021 | 0.235 |
| Core layer 2: attention | 46% | 0.0010 | 0.140 |
| Core layer 1: experts | 41% | 0.0010 | 0.185 |
| Core layer 1: router | 5% | 0.0000 | 0.130 |
| Core layer 2: experts | 0% | 0.0008 | – |
| Core layer 2: router | 0% | 0.0000 | – |
| Coda: feed-forward | 0% | 0.0004 | – |
| Coda: attention | 0% | 0.0005 | – |

*Prediction error is the mean absolute gap between the predicted and measured change in an item's margin. A "routing change" means at least one token in the item was sent to a different expert.*

- **Routing unchanged:** the prediction is essentially exact. Across every part, the per-item correlation between predicted and measured change is 1.00, and the error is about 0.001.
- **Routing changed:** the error is 0.13 to 0.39, a hundred to three hundred times larger. For comparison, the whole predicted effect of any of these 1% shrinks is under 0.006.
- **Position decides.** Parts after the last router never change the routing, so edits there are predictable. Parts before it nearly always do.

**Why.** Each core layer's router scores 32 experts and keeps the top 2. That choice is a step function: nothing changes until one expert's score overtakes another's, and then a different sub-network runs. Gradients are blind to steps. This model's routing decisions are also close calls: a later test found that rounding the weights by a relative 0.17% is enough to flip a decision in every item. A likely reason is that training rewards spreading tokens evenly across experts, which pulls the router's scores toward a tie.

**What it means.** Any method that edits weights using gradients, which includes ordinary fine-tuning, is working with a wrong map whenever the edit sits upstream of a router. The error is not small. This is specific to mixture-of-experts models with hard routing, which LoopMind is, and it compounds in a looped model, where every pass routes again.

## 3. What changing the weight values does

Each row is a change applied to all the weight matrices, measured against the unedited model.

| Change | Held-out loss (4.184 unedited) | Answers that flipped | Shift in next-token probabilities |
| --- | ---: | ---: | ---: |
| **Precision** | | | |
| Keep 12 of 23 mantissa bits | 4.184 | 0% | 0.0% |
| Keep 8 mantissa bits | 4.184 | 3.1% | 0.3% |
| Keep 4 mantissa bits | 4.195 | 4.8% | 3.8% |
| Keep 2 mantissa bits | 4.285 | 9.7% | 12.8% |
| Keep 0 mantissa bits (powers of two) | 5.432 | 22.2% | 52.5% |
| **Fewer bits per weight** | | | |
| 8-bit weights | 4.184 | 2.5% | 1.7% |
| 6-bit weights | 4.191 | 9.0% | 5.9% |
| 4-bit weights | 4.386 | 15.5% | 24.2% |
| 3-bit weights | 5.679 | 29.1% | 60.9% |
| Signs only (1 bit) | 7.556 | 33.9% | 85.3% |
| **Small weights** | | | |
| Zero the smallest 10% | 4.192 | 7.0% | 5.2% |
| Zero the smallest 30% | 4.388 | 15.1% | 24.6% |
| Zero the smallest 50% | 6.084 | 30.3% | 71.8% |
| Zero a random 10% | 5.186 | 24.0% | 51.3% |
| **Bit errors** | | | |
| Flip the sign of 0.1% of weights | 4.205 | 8.4% | 9.7% |
| Flip the sign of 1% of weights | 4.467 | 17.2% | 29.7% |
| Flip the top exponent bit of 0.0001% of weights (about 10 weights) | 5.617 | 25.8% | 41.5% |

*Held-out loss is the model's error on unseen text; lower is better. "Answers that flipped" counts items that went from right to wrong or wrong to right. The last column is the total-variation distance between the two models' next-token distributions, averaged over sampled text.*

- **A weight's low-order bits are noise.** With 12 of 23 mantissa bits, nothing measurable changes. With 8, the loss is unchanged to three decimals. A 10M-parameter model does not need 32-bit weights to *run*. (It did need them to *train*: see [architecture.md, Decision 16](architecture.md#decision-16-full-precision-numbers-f32).)
- **8-bit weights are free, 4-bit weights are not.** Loss is unchanged at 8 bits, up 0.007 at 6, up 0.2 at 4.
- **The sign alone is not enough.** One-bit weights lose almost everything. Magnitude carries real information here.
- **Small weights are nearly, but not fully, dispensable.** Zeroing the smallest 10% costs 0.008 in loss; a random 10% costs 1.0. But the smallest 30% cost 0.2 and the smallest 50% break the model, so "small" does not mean "unused".
- **The exponent is the dangerous part of a weight.** Flipping the top exponent bit turns a weight of 0.03 into about 10³⁷. About ten such weights out of 9.9 million raise the loss by 1.4. Sign flips are far more forgiving: a thousand times as many cost about a seventieth as much.
- **Answers flip even when nothing else moves.** At 8 mantissa bits the loss is unchanged, yet 3% of answers changed sides. Those are items whose margin was close to zero. Accuracy on borderline items is a noisy instrument.

## 4. Weight changes and sampled text

A model does not output text. It outputs a probability for every possible next token, and a **sampler** turns a random number into a choice. To ask "did the edit change what the model says?", the same random numbers were given to the unedited and the edited model.

Two samplers were compared:

- **The standard one (CDF).** Line the tokens up in a fixed order, each taking a slice of the interval from 0 to 1 as wide as its probability. Draw one random number and pick the token whose slice it lands in.
- **Noise sampling (Gumbel-max).** Give every token its own fixed random bonus, add it to the token's score, and pick the highest. It draws from exactly the same distribution.

| Change | Shift in probabilities | Same token: standard sampler | Same token: noise sampler | Tokens before the texts diverge (of 24): standard | noise |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keep 12 mantissa bits | 0.0% | 97.2% | 100.0% | 18.8 | 24.0 |
| Keep 8 mantissa bits | 0.3% | 85.9% | 99.9% | 6.3 | 23.1 |
| 8-bit weights | 1.7% | 74.7% | 98.1% | 2.5 | 20.5 |
| Keep 4 mantissa bits | 3.8% | 63.2% | 94.9% | 1.9 | 13.7 |
| Zero the smallest 10% | 5.2% | 60.0% | 92.0% | 1.8 | 10.7 |
| 6-bit weights | 5.9% | 59.7% | 91.3% | 1.2 | 8.9 |
| Flip the sign of 0.1% | 9.7% | 52.4% | 86.5% | 1.0 | 7.8 |
| 4-bit weights | 24.2% | 40.0% | 67.5% | 0.6 | 2.6 |

- **The standard sampler amplifies tiny changes.** A 0.3% shift in the probabilities changes its choice 14% of the time. The reason is the lining-up: when any token's slice grows or shrinks, every slice after it moves, so a random number that used to land in one token's slice now lands in a neighbor's. With 6,400 tokens there are a lot of boundaries to move.
- **Noise sampling tracks the real change.** No sampler can agree more often than 100% minus the shift in probabilities. Noise sampling stays within a few points of that limit.
- **Text diverges fast, then completely.** Once one token differs, everything after is conditioned on different text. With the standard sampler, 8-bit weights give the same continuation for 2.5 tokens on average; with noise sampling, 20.5.

**What it means.** Comparing two versions of a model by fixing the seed and reading the outputs tells you almost nothing with the standard sampler: the texts will differ even when the models are practically identical. To see what an edit really changed, either compare the probabilities directly, or sample both models with shared per-token noise. This applies to any model, not just this one.

## 5. Editing the weights to fix wrong answers

**Goal.** Make the model prefer the grammatical sentence in the 16 BLiMP categories about agreement ("this sketch", not "this sketches"), and measure the cost.

**Method.** 160 agreement items drive the edits, and 160 unseen items from the same categories are held out. The other 51 categories (1,020 items) show side effects. Each round computes the gradient that would most help the items the model gets wrong and steps the weights by a fixed 0.3% of their overall size. Four choices of *which* weights may change are compared, each starting from the unedited model and taking six steps of that same size.

**After six rounds:**

| Weights edited | Edited items right | Unseen items, same categories | Other categories | Held-out loss | Sampling: same token (noise sampler) |
| --- | ---: | ---: | ---: | ---: | ---: |
| *Unedited* | 46.3% | 63.1% | 53.5% | 4.184 | 100% |
| All weights | 99.4% | 76.2% | 54.5% | 4.382 | 69.1% |
| The 1% with the largest gradient | 100.0% | 72.5% | 52.7% | 4.435 | 64.6% |
| A random 1% | 100.0% | 71.2% | 53.9% | 4.216 | 86.7% |
| Only weights after the last router | 100.0% | 68.8% | 53.8% | 4.232 | 84.0% |

**How well each round went as predicted** (gain in the edited items' average margin):

| Weights edited | Round 1: predicted → measured | Round 2 | Rounds that went backwards |
| --- | --- | --- | ---: |
| All weights | +7.6 → +3.0 | +4.9 → −0.5 | 2 of 6 |
| The 1% with the largest gradient | +6.0 → +2.3 | +3.6 → −0.5 | 2 of 6 |
| A random 1% | +0.76 → +0.82 | +0.67 → +0.62 | 0 of 6 |
| Only weights after the last router | +1.97 → +1.77 | +1.31 → +1.11 | 0 of 6 |

What the comparison shows:

- **Every method fixes the edited items.** All four reach 99–100%. Fixing the examples you train on is easy and proves little.
- **Generalization is partial.** Unseen items of the same kind improve by 6 to 13 points, from 63%. With 160 items, differences of under about 8 points between methods are not reliable, so the methods cannot be ranked on this column.
- **The damage differs by a factor of six.** Editing all weights, or the highest-gradient 1%, raises held-out loss by 0.20 to 0.25, about what rounding to 4-bit weights costs. A random 1%, or only the weights after the last router, raises it by 0.03 to 0.05.
- **Other categories did not move** for any method: within a point or two of 53.5%.
- **The two damaging methods are also the two unstable ones.** They went backwards in two rounds of six, and got well under half of the gain the gradient promised. The two gentle methods moved steadily and close to prediction.
- **Edits after the last router changed no routing decision**, as designed, and were among the two least damaging.

**A flaw in this comparison.** The four methods took steps of the same *size*, but the same size is not the same *force*. A step along the full gradient was predicted to gain 7.6; a step of the same size confined to a random 1% of weights was predicted to gain 0.76. So "all weights" was effectively taking steps ten times as aggressive, and much of its instability may be step size, not which weights were touched.

### Second run: a third of the step size

Steps of 0.1% instead of 0.3%, and the items split between edited and held-out by a hash of their id, so the split no longer follows file order (165 edited, 155 held out).

| Weights edited | Edited items right | Unseen items, same categories | Other categories | Rise in held-out loss | Routing decisions changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| *Unedited* | 56.4% | 52.9% | 53.5% | – | – |
| All weights | 100.0% | 61.3% | 54.6% | 0.042 | 20.4% |
| The 1% with the largest gradient | 99.4% | 67.1% | 53.4% | 0.051 | 23.0% |
| A random 1% | 81.8% | 60.0% | 53.6% | 0.007 | 8.2% |
| Only weights after the last router | 100.0% | 65.2% | 53.8% | 0.018 | 0.0% |

**Predicted against measured gain, round by round:**

| Round | All weights | Top 1% by gradient | Random 1% | After the last router |
| ---: | --- | --- | --- | --- |
| 1 | +2.17 → +1.76 | +1.67 → +1.29 | +0.21 → +0.25 | +0.626 → +0.616 |
| 2 | +1.63 → +0.78 | +1.30 → +0.82 | +0.21 → +0.21 | +0.600 → +0.592 |
| 3 | +1.47 → +0.75 | +1.02 → +0.54 | +0.21 → +0.24 | +0.557 → +0.554 |
| 4 | +1.90 → +1.27 | +1.25 → +0.63 | +0.21 → +0.18 | +0.548 → +0.553 |
| 5 | +1.39 → +0.64 | +1.33 → +0.68 | +0.21 → +0.24 | +0.609 → +0.622 |
| 6 | +0.97 → +0.14 | +1.56 → +0.44 | +0.20 → +0.15 | +0.655 → +0.669 |

- **Edits after the last router do exactly what the gradient says.** Predicted and measured gains agree to within 2% in every round, and no routing decision changes. This is the routing result of Section 2 holding up over a multi-step edit.
- **Edits to all weights get about half of what was promised**, and the shortfall grows as more routing decisions change (12% of them after round 1, 20% after round 6).
- **After-router edits reach 100% on the edited items for less than half the damage**: held-out loss up 0.018, against 0.042 for all weights and 0.051 for the top-gradient 1%.
- **The smaller step removed the oscillation.** No method went backwards. So the instability in the first run was partly step size, as suspected.
- **Unseen items improve by 7 to 14 points** for every method. With 155 items the methods still cannot be ranked on this, and the round-to-round swings (61% to 72% and back for "all weights") show how noisy it is.

### Third run: six ways to edit, all after the last router

The starter algorithms in [`supplementary/lab`](../supplementary/lab/README.md), on the same items and step size, each confined to weights after the last router:

| Algorithm | Edited items right | Unseen items, same kind | Rise in held-out loss | Shift in next-token probabilities |
| --- | ---: | ---: | ---: | ---: |
| *Unedited* | 56.4% | 52.9% | – | – |
| Plain gradient | 100% | 65.2% | 0.018 | 7.0% |
| Anchored (pulled back toward the original weights where other behavior is sensitive) | 100% | 60.6% | **0.007** | **4.1%** |
| Projected (the part that hurts other behavior removed) | 100% | 65.2% | 0.015 | 6.9% |
| Low-rank (4 directions per matrix) | 100% | 61.3% | 0.025 | 8.6% |
| Gradient, then snapped to 8-bit weights | 100% | 66.5% | 0.020 | 7.7% |
| Hybrid (gradient here, evolution on the routers) | 100% | 63.9% | 0.018 | 7.1% |

- **Anchoring does what it is for.** It reaches the same 100% for well under half the damage of the plain gradient (0.007 against 0.018) and moves sampled text least. Its unseen-item score is lower, though within the noise of 155 items.
- **Projection helps a little** (0.015 against 0.018) at the cost of one extra gradient per round.
- **A low-rank edit is not gentler here.** It did slightly more damage than the full update.
- **An edit survives 8-bit weights.** Snapping to the grid after every step changes 1.8% of routing decisions and costs almost nothing extra.
- These are first versions with default settings, one run each. The ordering on damage is the finding; the unseen-item column cannot rank them.

### Fourth run: every method pushing equally hard

This is the fair version of the first comparison. Each round, every method takes the step its gradient predicts will raise the edited items' average margin by 0.5, so the methods differ only in *which* weights they move. A fifth method is added: the routers alone.

| Weights edited | Edited items right | Unseen items | Rise in held-out loss | Size of the weight change | Routing decisions changed | Measured ÷ predicted gain, per round |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| *Unedited* | 56.4% | 52.9% | – | – | – | – |
| All weights | 100% | 63.2% | 0.015 | 0.12% | 11.3% | 0.91 to 1.05 |
| Top 1% by gradient | 100% | 63.2% | 0.022 | 0.15% | 13.9% | 0.83 to 1.06 |
| A random 1% | 99.4% | 65.8% | 0.035 | 1.26% | 14.6% | 0.83 to 1.05 |
| Only after the last router | 100% | 63.2% | 0.015 | 0.46% | 0.0% | 0.99 to 1.02 |
| Routers only | 73.9% | 59.4% | 0.040 | 0.85% | 32.7% | −0.12 to 0.68 |

- **At equal force, editing all the weights is as gentle as editing after the router.** Both cost 0.015 in held-out loss. The earlier runs' "less than half the damage" for after-router edits was mostly the step-size flaw, as suspected. That conclusion is withdrawn.
- **What remains true is predictability.** After the last router, measured gain is within 2% of predicted in every round, with no routing change. Across all weights it is within about 10%, with one routing decision in nine changed. With steps this small, most routing changes are harmless.
- **Editing everything needs the smallest change.** The full gradient reaches the goal moving the weights by 0.12% of their size. Confining the edit costs more movement for the same effect: four times as much after the router, ten times for a random 1%.
- **A random subset is the worst broad choice** at equal force: more than twice the damage of the full gradient.
- **The routers are the one place the gradient fails outright.** It got between none and two-thirds of the gain it predicted, went backwards once, changed a third of all routing decisions, did the most damage, and still fixed far fewer items. That is the gradient steering the one component whose effect it cannot see. Evolution on the same 16,384 weights did the opposite: gains the gradient did not predict, and no damage ([es-notes.md](es-notes.md)).

### The looped model

The second run's settings (equal step size, 0.1%) on the looped model at 4 loops. Here "after the last router" is the coda alone, 8% of the weights.

| Weights edited | Edited items right | Unseen items | Rise in held-out loss | Routing decisions changed | Measured ÷ predicted gain |
| --- | ---: | ---: | ---: | ---: | --- |
| *Unedited* | 52.1% | 56.8% | – | – | – |
| All weights | 100% | 73.5% | 0.035 | 23.6% | 0.29 to 0.74 |
| Top 1% by gradient | 98.2% | 69.7% | 0.049 | 25.8% | 0.30 to 0.74 |
| A random 1% | 80.6% | 62.6% | 0.007 | 11.4% | 0.68 to 1.20 |
| Coda only | 87.3% | 61.3% | 0.006 | 0.0% | 1.01 in every round |
| Routers only | 77.6% | 58.7% | 0.009 | 24.6% | 0.89 to 2.37 |

The same picture as the no-loop model at the same step size: coda edits track the prediction exactly, edits across all weights get a third to three-quarters of it. The coda alone is too small to fix everything in six rounds (87%). This run has the equal-step flaw too. The equal-force version:

| Weights edited | Edited items right | Unseen items | Rise in held-out loss | Size of the weight change | Routing decisions changed | Measured ÷ predicted gain |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| *Unedited* | 52.1% | 56.8% | – | – | – | – |
| All weights | 99.4% | 65.8% | 0.011 | 0.12% | 17.3% | 0.76 to 1.23 |
| Top 1% by gradient | 98.2% | 67.7% | 0.015 | 0.15% | 18.9% | 0.78 to 1.22 |
| A random 1% | 97.6% | 67.1% | 0.027 | 1.21% | 18.2% | 0.60 to 1.14 |
| Coda only | 99.4% | 65.2% | 0.015 | 0.99% | 0.0% | 1.01 to 1.04 |
| Routers only | 79.4% | 58.1% | 0.031 | 0.76% | 31.9% | 0.18 to 1.18 |

Every conclusion from the no-loop model's equal-force run repeats on the looped model: the full gradient is as gentle as the coda-only edit or gentler, the coda-only edit is the predictable one, a random subset does more damage, and the routers respond worst to a gradient. The full gradient is less predictable here than without the loop (within about 25% instead of 10%), which fits a model that makes four times as many routing decisions.

**The state-normalized model.** The equal-step run (0.1% per round) on the looped model with a normalized state, which trains to a better loss:

| Weights edited | Edited items right | Unseen items | Rise in held-out loss | Routing decisions changed | Measured ÷ predicted gain |
| --- | ---: | ---: | ---: | ---: | --- |
| *Unedited* | 50.3% | 60.6% | – | – | – |
| All weights | 100% | 72.3% | 0.025 | 19.9% | 0.18 to 0.79 |
| Top 1% by gradient | 99.4% | 73.5% | 0.029 | 22.5% | 0.36 to 0.77 |
| A random 1% | 75.8% | 63.9% | 0.006 | 10.3% | 0.88 to 1.13 |
| Coda only | 98.2% | 63.9% | 0.035 | 0.0% | 0.97 to 1.01 |
| Routers only | 72.1% | 59.4% | 0.007 | 30.2% | 0.85 to 2.03 |

- The pattern is the one both earlier models showed: the coda does what the gradient predicts, and edits that reach the routers get between a fifth and four fifths of it.
- **The coda does more here.** The same step fixes 98% of the edited items through the coda alone, against 87% in the looped model without the norm, and costs more loss (0.035 against 0.006). That fits the attribution result that this model's coda carries more of the answer.
- Coda edits still generalize least: unseen items rise 3 points, against 12 to 13 for edits across all weights. With about 155 unseen items that gap is suggestive, not established; it did appear in the other looped model too (61% against 70 to 74%).
- This run has the equal-step flaw of the second run, so its loss column does not rank the methods. The equal-force version follows.

The equal-force run on the same model, each round taking the step predicted to raise the edited items' margin by 0.5:

| Weights edited | Edited items right | Unseen items | Rise in held-out loss | Size of the weight change | Routing decisions changed | Measured ÷ predicted gain |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| *Unedited* | 50.3% | 60.6% | – | – | – | – |
| All weights | 97.0% | 67.1% | 0.009 | 0.12% | 13.5% | 0.80 to 1.05 |
| Top 1% by gradient | 98.2% | 69.7% | 0.011 | 0.15% | 15.9% | 0.52 to 1.02 |
| A random 1% | 99.4% | 71.0% | 0.023 | 1.32% | 18.0% | 0.74 to 1.05 |
| Coda only | 98.2% | 64.5% | 0.040 | 0.60% | 0.0% | 0.96 to 1.01 |
| Routers only | 75.8% | 63.9% | 0.031 | 0.79% | 44.1% | -0.03 to 0.94 |

- **The full gradient is again the gentlest.** For the same predicted gain it raises held-out loss least (0.009) with the smallest change to the weights, as in the other two models.
- **The coda is again the predictable one** (0.96 to 1.01 every round), and here it is also the most damaging (0.040), more so than in the other models. That fits this model putting more of the answer in the coda.
- **The routers respond worst to a gradient**, as before: one round even moved the margin slightly the wrong way.
- **One earlier conclusion does not hold here.** On the first two models the full gradient and the coda-only gradient cost about the same loss for the same predicted gain (0.014 against 0.015 without a loop, 0.011 against 0.015 looped). Here the coda costs more than four times as much (0.040 against 0.009). Location does matter in this model. The other two conclusions hold on all three: predictability follows routing, and the routers should not be steered by gradient.



**Where this leaves the comparison.**

1. **Predictability is about routing.** Edits that cannot change a routing decision do exactly what the gradient says. This held in every run on both models.
2. **Damage follows force more than location, on two of three models.** Given the same predicted gain, the full gradient and the after-router gradient cost about the same in the no-loop and the original looped model. In the state-normalized looped model the coda-only edit cost more than four times as much, so this is not general. Small steps make routing changes mostly harmless.
3. **Do not steer the routers by gradient.**
4. **No method generalizes better than another** on the evidence so far: unseen items improve by 6 to 17 points for all of them, and with about 155 items the differences are noise.
5. **Anchoring reduces damage** at a given result (third run), and is the one refinement that clearly helped.

## 6. The looped model

The same attribution and perturbation runs on `runs/wp-loop4`, LoopMind at 4 loops (53.9% of the same 670 items right).

**Routing gets worse, as expected.** In a looped model every pass routes again, so anything that changes the state on one pass can change the routing on the next.

| Part shrunk by 1% | Items with a routing change: no loop | 4 loops |
| --- | ---: | ---: |
| Prelude: feed-forward | 100% | 100% |
| Prelude: attention | 80% | 99.7% |
| Core layer 1: experts | 41% | 100% |
| Core layer 2: experts | **0%** | **100%** |
| Core layer 2: attention | 46% | 100% |
| Core layer 2: router | 0% | 19% |
| Coda: feed-forward | 0% | 0% |
| Coda: attention | 0% | 0% |

- In the model without a loop, the last core layer's experts sit after the final routing decision and can be edited safely. With a loop they feed the next pass's routers, and a 1% change reroutes every item.
- **In the looped model, only the coda is safe to edit by gradient.** That is 8% of the weights.
- Across parts, the gradient's prediction of a 10% shrink correlates 0.74 with the measured effect without the loop and 0.21 with it.

**State normalization does not cure it.** The looped model with a normalized state ([whitepaper.md, Section 5.4](whitepaper.md#54-recipe-ablations)) trains to a much better loss, so it was put through the same attribution. A 1% change to any part before the coda still reroutes 90 to 100% of items. What changed is the size of the surprise: when routing flips, the gap between predicted and measured change is about a quarter smaller in every part (0.22 against 0.29 for the prelude's feed-forward, 0.10 against 0.13 for the last core layer's experts). The coda also carries more of the answer, 13% of importance against 7.5%. So normalization makes routing flips somewhat less costly without making them rarer.

**The exact twin confirms that the loop causes the rerouting.** The state-normalized model trained to run once has the same layers and the same norm, and differs only in looping. Its attribution, at one pass, against the looped model's at four:

| Part shrunk by 1% | Items rerouted: same model run once | looped, 4 passes |
| --- | ---: | ---: |
| Prelude: feed-forward | 81% | 99% |
| Prelude: attention | 83% | 99.7% |
| Core layer 1: experts | 43% | 95% |
| Core layer 2: experts | **0%** | **90%** |
| Core layer 1: attention | 67% | 98% |
| Core layer 2: attention | 42% | 98% |
| Core layer 1: router | 4% | 21% |
| Core layer 2: router | 0% | 15% |
| Coda: feed-forward and attention | 0% | 0% |

- Run once, the last core layer's experts sit after the last routing decision, so a change there reroutes nothing, as in the plain no-loop model. Looped, the same weights feed the next pass's routers and reroute 90% of items.
- Run once, every part where routing never changes has a gradient prediction that fits each item exactly (fit 1.00). That holds for the coda in both models.
- When routing does flip, the gap between predicted and measured change is about the same in the two models (0.25 against 0.22 for the prelude's feed-forward). What the loop adds is how many routing decisions a change can reach, not how much each flip costs.
- The two spread their importance across the model almost identically: the prelude 37% run once against 35% looped, the core's experts 26% against 28%, the coda 13% against 13%. Looping changes how fragile the routing is, not where the answer is carried.

**Perturbing every weight at once gives a different picture.** The twin also went through the perturbation runs. When all weights change together, the share of routing decisions that change is about the same with and without the loop:

| Change to every weight | Routing decisions changed: run once | looped | Same token, standard sampler: run once | looped |
| --- | ---: | ---: | ---: | ---: |
| Keep 8 mantissa bits | 0.3% | 0.4% | 87% | 86% |
| 8-bit weights | 1.8% | 2.2% | 76% | 76% |
| Zero the smallest 10% | 5.8% | 7.0% | 63% | 64% |
| 4-bit weights | 21.0% | 21.1% | 38% | 40% |
| Signs only | 71.8% | 63.9% | 0.3% | 1.2% |

- Each routing decision is about as fragile in both models. What differs is reach. Run once, a change after the last router cannot reach any routing decision. Looped, every part of the core feeds a later pass's routers, so a change anywhere reaches some of them. Each item also has four times as many decisions that could flip.
- So "the loop makes routing fragile" is better put as "the loop leaves no part of the core downstream of every routing decision". That is why only the coda can be edited predictably in a looped model.
- Everything else about weight changes matches between the two, as it did across the three earlier models: precision down to 8 bits and the smallest 10% of weights are nearly free, signs alone destroy the model, and the standard sampler diverges far more than the distributions do.

This may bear on the main comparison in the [whitepaper](whitepaper.md), where the looped model trains to a worse loss than the same model run once. Training is also a sequence of small gradient-guided edits. If each one reroutes tokens in ways the gradient cannot see, and a loop multiplies the routing decisions, the looped model is training on a rougher surface. That is a hypothesis this study suggests, not something it has shown.

**A first test went against it.** Round two of the whitepaper trained the state-normalized looped model with soft routing, where every expert is weighted by its router probability and nothing flips. It reached a held-out loss of 4.139 against 4.089 with hard top-2 routing ([whitepaper.md, Section 5.4](whitepaper.md#54-recipe-ablations)). A smooth surface did not train better. Sampled routing, which keeps the hard cut and adds noise to the router in training, was the other test. It reached 4.176, worse than soft routing. Neither way of smoothing the routing helped training at this scale.

**Everything else replicates.** The precision, small-weight, bit-flip, and sampling results on the looped model match the no-loop model closely:

| Change | Rise in held-out loss: no loop | 4 loops | Same token, standard sampler: no loop | 4 loops | Same token, noise sampler: no loop | 4 loops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keep 8 mantissa bits | 0.000 | 0.001 | 86% | 84% | 100% | 100% |
| 8-bit weights | 0.000 | 0.000 | 75% | 77% | 98% | 98% |
| Zero the smallest 10% | 0.008 | 0.008 | 60% | 61% | 92% | 93% |
| Zero a random 10% | 1.002 | 0.864 | 19% | 19% | 42% | 45% |
| 4-bit weights | 0.203 | 0.170 | 40% | 38% | 67% | 68% |
| Signs only | 3.372 | 3.706 | 1% | 0% | 12% | 10% |
| Flip the top exponent bit in ~10 weights | 1.433 | 2.546 | 29% | 20% | 55% | 42% |

Two models trained separately agreeing this closely makes those findings much more likely to be properties of the architecture and size, not accidents of one run.

**A third model agrees.** The looped model with a normalized state (55.8% of the 670 items right, held-out loss 4.158 on this slice) went through the same perturbations:

| Change | Rise in held-out loss | Same token, standard sampler | Same token, noise sampler | Routing decisions changed |
| --- | ---: | ---: | ---: | ---: |
| Keep 12 mantissa bits | 0.000 | 97% | 100% | 0.0% |
| Keep 8 mantissa bits | 0.000 | 86% | 99% | 0.4% |
| 8-bit weights | -0.001 | 76% | 97% | 2.2% |
| Zero the smallest 10% | 0.002 | 64% | 93% | 7.0% |
| Zero a random 10% | 0.793 | 23% | 49% | 45.8% |
| 4-bit weights | 0.175 | 40% | 67% | 21.1% |
| Signs only | 3.379 | 1% | 11% | 63.9% |
| Flip the top exponent bit in ~10 weights | 1.236 | 25% | 52% | 15.7% |

- Every row is within a few points of the two earlier models. The only visible difference is that zeroing the smallest 10% of weights costs 0.002 here against 0.008.
- This report also counts routing decisions, which the earlier two did not. **Changes that leave the loss alone still move the routing.** 8-bit weights change 2.2% of all expert choices and zeroing the smallest 10% changes 7.0%, with no loss to show for it. So a routing flip is usually harmless on its own. A likely reading, not tested here, is that many expert pairs are near substitutes for a given token. That fits Section 2, where a flip makes the gradient's prediction wrong without necessarily making the model worse.
- The standard sampler diverges under changes the routing barely notices: 86% same-token agreement at 0.4% of routing decisions changed. Its sensitivity comes from the sampler, not from routing.

## What this suggests for alignment tuning

These are working conclusions from two weak models. Each needs to be re-tested on the 500M-token models. A review of published methods for changing model behavior, and which can be built with the tools here, is in [the alignment research notes](../supplementary/research/alignment-algorithms.md).

1. **Know where the routers are.** In a mixture-of-experts model, edits downstream of the last routing decision behave exactly as predicted. Edits upstream are predictable only for small steps, and edits to the routers themselves are not predictable at all. Use small steps, and leave the routers to a method that scores the model as it runs.
2. **Check predictions, don't trust them.** For every edit, compare the measured change with the gradient's forecast. A large gap means the edit did something the method did not intend. The tools here report that gap on every round.
3. **Measure three things beyond the target:** unseen examples of the same behavior (did it generalize, or memorize?), unrelated behaviors, and general loss.
4. **Never judge an edit by re-sampling with the same seed.** Compare distributions, or use shared-noise sampling.
5. **Behaviors are not stored in a few weights.** Importance is spread over a third of the model. Editing "the weights responsible" means editing a great many.
6. **Report the answer's own probability, not only the margin.** A margin can widen while the correct answer becomes *less* likely, if the wrong answer falls faster. The published work on preference tuning names this failure. The edit runs now report the correct answer's log-probability beside the margin. A first small check (two rounds, about 30 edited items) showed the pattern: the margin rose by 2.8 while the correct answer's log-probability rose by 0.14, and on unseen items it fell by 0.6 even as accuracy rose. So these edits work mostly by suppressing the wrong answer. Full-size runs with this column are the next step before drawing on it.
7. **Precision is a free variable; structure is not.** These models tolerate heavy rounding of their weights. That leaves room for storing or shipping them compactly, and it means low-order bits cannot be relied on to carry anything.

## Prior work

MoEEdit (Gu et al., 2026, [arXiv 2602.10965](https://arxiv.org/abs/2602.10965)) says it is the first to identify routing instability as a central obstacle to editing mixture-of-experts models, and measures how much ordinary edits reroute tokens in 20B and 30B models. This study was done without knowing of it and does not claim that finding. What it adds, at a very different scale: how large a gradient's error is when a routing decision flips and that it is exact when none does, hard top-2 routing trained from scratch at 10M parameters, and what looping the core changes.

## Limits

- **Two models, both weak.** About 54% on the test items. On models this close to chance, "right" and "wrong" answers are often near-ties.
- **One kind of behavior.** Grammatical preference between two sentences. Nothing here has been tested on question answering or instruction following.
- **Gradient × weight is a first-order measure.** Section 2 shows exactly where it fails.
- **Routing changes are counted per item.** "At least one token rerouted" saturates at 100% quickly. The next runs count the share of routing decisions that changed.
- **The edit comparison matched step size, not predicted effect.** See Section 5.
- **Sampling used 36 continuations of 24 tokens** from 12 prompts, at temperature 0.8.
- **No statistical error bars yet.** With 670 items, an accuracy difference under about 4 points is noise.

## Running it

```bash
scripts/weight_study.sh runs/wp-noloop 1 noloop     # checkpoint, loop count, name
```

It builds a CPU-only binary in `target-study/` and writes `runs/study/{attribute,perturb,tune}-<name>.{json,md}`. The three steps are also commands on their own: `loopmind study-attribute`, `study-perturb`, and `study-tune`. On this laptop's CPU, one model takes roughly two to three hours, and a GPU training run alongside it slows by about 15%.

The code is in [`crates/loopmind-train/src/study.rs`](../crates/loopmind-train/src/study.rs). The engine functions it builds on (reading and writing weights by name, and the gradient of an answer's log-probability with respect to every weight) are in [`crates/loopmind-model/src/engine.rs`](../crates/loopmind-model/src/engine.rs), with a test that checks the gradient against a finite difference.

## Next iterations

1. Finish the equal-force edit comparison on the looped model.
2. Run the edit comparison on the looped model, where only the coda is safe to edit.
3. Test whether the instability is the routing: edit with the routing frozen to the unedited model's choices and see if the predictions hold. Separately, edit without gradients at all: [es-notes.md](es-notes.md) describes evolution strategies and a first run, including edits to the routers alone.
4. Repeat on the 500M-token models, where far more answers are confidently right.
5. Move from grammar to answers: the same tools on question-and-answer pairs from the SFT models.
