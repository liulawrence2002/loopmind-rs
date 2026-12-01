# LoopMind: a looped mixture-of-experts core at 10M parameters

*Draft.* The method and setup below describe the code as it is. Sections marked **[pending]** fill in from `runs/whitepaper/results.md`, which `scripts/whitepaper.sh` regenerates after every stage. The decision rules in [Section 4.6](#46-decision-rules) were written before the runs they decide. That section records each revision and what was known when it was made.

## Abstract

LoopMind is a 9.9M-parameter language model that runs one shared two-layer core, a sparse mixture of experts, a variable number of times per token. It follows the recurrent-depth design of Huginn (Geiping et al., 2025), with MoE feed-forward layers in the core as in MoEUT (Csordás et al., 2024). Each token activates 2.4M parameters per pass, and the loop count `r` is drawn at random during training and chosen freely at inference.

We ask three questions at this scale:
1. At equal parameters, does looping the core beat running it once?
2. At equal compute, how does a looped shared core compare with a standard transformer whose layers are all distinct?
3. Does accuracy keep improving when the model loops more at inference than it usually did in training?

The comparison runs train on 50M tokens; the main runs train on 500M. Models are compared on held-out loss and on eight standard zero-shot benchmarks scored by log-likelihood. After 50M tokens every benchmark except BLiMP is at chance, so the 50M comparisons rest on held-out loss.

Results so far, at 50M tokens and one training run per model unless noted:
- **As first designed, looping loses.** The looped model reaches a held-out loss of 4.200; the same parameters run once reach 4.138.
- **One change turns that around.** Normalizing the state after the input is added back, at a cost of 256 parameters, gives 4.089. That is 0.049 better than the same layers run once, where two seeds of that model differ by 0.003. The gain belongs to the loop: run once, the normalized model scores 4.179, worse than without the norm.
- **At equal training time the loop loses, by a wide margin.** A single pass is 2.53 times faster to train. Given the looped model's training time, the single-pass model reaches 3.507 against 4.089. At this scale, looping costs far more time than it is worth.
- **The learning rate was under-tuned for every 50M run.** It is the edge of a two-point grid. The same model at the same token count is 0.24 ahead in training loss when its rate is not decayed early. That effect is larger than nearly every difference between variants reported here, so the 50M rankings are provisional.
- **Distinct layers still win at equal compute.** An unshared model with the same compute and three times the parameters reaches 3.991.
- **Looping more than in training does not help.** Loss is lowest at the training mean and rises slowly past it; with the normalized state it is 0.073 above its best at eight times the training mean.
- **Nothing else tried helped the normalized model.** A fixed loop count made it worse (4.205), eight active experts instead of two made no difference (4.090), soft routing (4.139), sampled routing in training (4.176), and a loss on an earlier pass (4.112) were all worse, and averaging the balance loss over passes made no difference (4.092). The plain recipe published for small looped models reached 4.221 at 4 loops and 4.128 at 2.

**[pending: learning curves and the tuned models.]** At 500M tokens the state-normalized looped model reaches held-out **2.912** at `r = 4` against the no-recurrence baseline's **2.983** at `r = 1` (lead **0.071**). Benchmark mean peaks at **38.7%** (`r = 4`) against the baseline's **38.2%**; BLiMP **69.2%** against **66.8%**. The mean lead is half a point on tasks that are still near chance outside BLiMP and a few others; the easy-question set does not rise with `r`.

## 1. Introduction

Small language models are limited by parameters. Two lines of work loosen the tie between parameters and compute in opposite directions:
- **Mixtures of experts** store many feed-forward blocks but run few per token (Shazeer et al., 2017; Fedus et al., 2022).
- **Weight sharing across depth** runs the same layers several times. Examples are the Universal Transformer (Dehghani et al., 2019), ALBERT (Lan et al., 2020), and, with a variable loop count trained for test-time compute, Huginn (Geiping et al., 2025).

MoEUT combines the two, so that shared layers stay wide without costing more per token (Csordás et al., 2024).

These results come from models of tens of millions to billions of parameters. LoopMind tests the combination at about 10M parameters, the scale of TinyStories models (Eldan and Li, 2023) and the smallest Pythia models (Biderman et al., 2023). At that size every parameter is scarce. If recurrence pays for itself anywhere, it should be here.

The whole pipeline is written in Rust on Burn and trains on a single 8 GB laptop GPU: tokenizer, data, pretraining, SFT, evaluation, and a local chat server.

## 2. Architecture

[architecture.md](architecture.md) explains each choice below for a general reader: what it is, why it was made, what it costs, and whether this project tested it.

| Stage | Layers | Feed-forward |
| --- | --- | --- |
| Prelude | 1 | dense SwiGLU, width 768 |
| Core | 2, shared across loop passes | 32 SwiGLU experts of width 128, top-2, routed again every pass |
| Coda | 1 | dense SwiGLU, width 768 |

Each layer is pre-norm: RMSNorm, attention, residual, RMSNorm, feed-forward, residual. Attention is grouped-query, with `d_model` 256, 4 query heads, 2 key/value heads, head dimension 64, RoPE with θ = 10⁶, and no biases. The vocabulary is 6,400 byte-level BPE tokens, trained on English, and the context is 1,024 tokens. Embeddings are tied with the output head.

The prelude maps the embedded tokens to a state `e`. The core then runs `r` times, starting from `s = e` and computing `s ← Core(s) + e` on each pass, so every pass sees the input again. The coda and a final RMSNorm map `s` to logits. The router picks each token's top two experts again on every pass, so a token can use different experts at different depths. A Switch-style load-balancing loss (Fedus et al., 2022), weighted 0.01, keeps the experts in use.

**Training the loop.** Each training sequence gets its own `r`, drawn from a Poisson distribution with mean 4 and clamped to 1–16. Gradients flow through the last 4 passes only. Earlier passes run without an autodiff graph, and their result enters as a constant. Memory therefore does not grow with `r`. Because each sequence has its own `r`, the micro-batch is one sequence.

**Parameters.** The model has 9,914,624 parameters. Of these, 1,638,400 are the tied embedding and 6,291,456 are experts, of which 393,216 are active per token. That leaves 2,377,984 active parameters per token per pass, excluding the embedding. Running the core `r` times multiplies compute, not parameters: the model does `2 + 2r` layer passes per token, or 10 at `r = 4`.

## 3. Comparison models

| Model | Params | Active | Layer passes per token | Training `r` |
| --- | ---: | ---: | ---: | --- |
| LoopMind (mean 4) | 9.91M | 2.38M | 2 + 2r (10 at r = 4) | Poisson(4), 1–16 |
| LoopMind (mean 8) | 9.91M | 2.38M | 2 + 2r | Poisson(8), 1–32 |
| No recurrence | 9.91M | 2.38M | 4 | 1 |
| Unshared, 10 layers | 30.0M | 4.79M | 10 | 1 |
| Single-pass baseline at equal time | 9.91M | 2.38M | 4 | 1, for as many steps as fit in the looped model's training time |

- **No recurrence** has LoopMind's exact layers and is trained with `r = 1`. It isolates what looping adds at fixed parameters.
- **Unshared** gives each of the 10 layer passes its own weights: 8 distinct core layers, run once. It matches LoopMind's compute at `r = 4` with three times the parameters. It is the usual way to spend the same compute.
- **LoopMind (mean 8)** trains with deeper loops. It tests whether inference beyond `r = 4` needs deeper training. In the first 50M-token run, held-out loss was lowest at `r = 4` and higher at `r = 8`. After SFT it was much higher at `r = 16`.

All four use the same tokenizer, data, optimizer, and schedule. They differ only in the model config: [configs/whitepaper/](../configs/whitepaper/).

**Recipe ablations.** After the no-recurrence model beat LoopMind at 50M tokens ([Section 5.2](#52-looping-at-equal-parameters)), four variants of LoopMind were added, each with one change:

| Variant | Change | Tests |
| --- | --- | --- |
| State norm | `s = RMSNorm(Core(s) + e)`, 256 more parameters | whether the state growing with `r` hurts |
| Fixed loops | every sequence trains with exactly 4 loops | the cost of a random loop count |
| Full backprop | loops capped at 8, gradients through all passes | the cost of truncating to the last 4 |
| Loop mean 2 | Poisson mean 2 | whether less looping suits this little data |

[next-steps.md](next-steps.md) gives the reasoning behind each.

**Round two.** A literature review ([notes](../supplementary/research/looped-moe-training.md)) and an independent review of the plan ([notes](../supplementary/research/strategy-review.md)) then proposed a second set of looped variants. Each starts from LoopMind plus whichever ablations the rules in [Section 4.6](#46-decision-rules) keep:

| Variant | Change | Tests |
| --- | --- | --- |
| Base (control) | none: the carried-forward ablations together | what the other variants are measured against |
| State norm, no loop | the state-normalized model run once | whether the norm, and not the loop, is what helped |
| Top-8 | 8 of 32 experts active per token, not 2 | whether the core's active path is too narrow |
| Top-8, retested | the same on the base without the fixed loop count | width on the base the later variants use |
| Top-8, no loop | the same model run once | what the loop adds at that width |
| Soft | every expert weighted by its router probability; no hard cut | whether the routing discontinuity hurts training |
| Sampled | in training, experts drawn at random, favoring the router's likelier choices (Gumbel top-k, noise scale 0.5) | the same, keeping sparse inference |
| Plain, 4 loops | no re-injection of the input, residual branches halved, a fixed 4 loops | the recipe published small looped models use |
| Plain, 2 loops | the same at a fixed 2 loops with full backpropagation | the same, at the depth those papers use |
| Deep supervision | a loss on one earlier pass, at half weight | whether every pass needs its own training signal |
| Averaged balance loss | balance penalty averaged over passes | an asymmetry found in review: the penalty was summed over passes, so the looped model carried four times the no-loop model's |

The control and the first top-8 run have a fixed loop count of 4 and state normalization. The control showed that pair to be worse than state normalization alone, so the variants after it start from state normalization with a variable loop count ([Section 4.6](#46-decision-rules)). The two plain recipes keep a fixed count, which they need. The plain, deep-supervision, sampled-routing and balance variants were first defined with 8 active experts; after the width retest they trained with 2 ([Section 4.6](#46-decision-rules)). All keep the looped core and the mixture of experts. Three models are named in the rest of the paper: "the looped model", the configuration these runs select; "its twin", the same model run once; and "the single-pass baseline", whichever of the twin and the plain no-recurrence model has the lower held-out loss at 50M tokens. The 500M comparison is between the looped model and the baseline.

## 4. Setup

### 4.1 Pretraining data

The mix is FineWeb-Edu 53%, Cosmopedia v2 25%, Simple English Wikipedia 10%, TinyStories 10%, and FABLE's English text corpus 2%. FineWeb-Edu is from Penedo et al. (2024), Cosmopedia from Ben Allal et al. (2024), and TinyStories from Eldan and Li (2023). Every dataset revision is pinned. The comparison runs use the first 50M tokens of each source in proportion; the main runs use 500M. Each source streams from its first row, so the 50M build is a prefix of the 500M one. Details are in [data.md](data.md#the-500m-mix).

### 4.2 Optimization

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, β = (0.9, 0.95), ε = 10⁻⁸, weight decay 0.1 |
| Batch | 32 sequences of 1,024 tokens (32,768 tokens) |
| Learning rate | peak 6e-4 or 3e-4 ([Section 4.6](#46-decision-rules)), linear warmup, cosine to a tenth of peak |
| Warmup | 100 steps at 50M tokens, 300 at 500M |
| Steps | 1,526 at 50M tokens, 15,259 at 500M |
| Gradient clipping | global norm 1.0 |
| Precision | f32 weights and optimizer state |
| Sequences per forward pass | 1. With a fixed loop count several sequences can share a pass, but on this GPU two at a time trained 14% slower and four ran out of memory |
| Hardware | one RTX 4070 Laptop GPU (8 GB); Rust 1.100 with Burn 0.22 on CUDA |

Each run uses seed 42 and one epoch. The no-recurrence model is also trained at seed 7, which changes the initialization and the data order; its gap to seed 42 sets the threshold of [Section 4.6](#46-decision-rules). The looped model chosen for the 500M runs gets a seed-7 run too, which also changes its sampled loop counts. Validation measures next-token loss on 64 held-out pretrain sequences at fixed `r`.

### 4.3 Held-out loss

The main measure is next-token loss, in nats per token, on validation sequences that never enter training. `loopmind val-loss` scores a checkpoint at each fixed `r` on the same sequences for every model: the whole validation split of the 50M mix (480 sequences, 491,520 tokens), or 960 sequences of the 500M mix. A difference of 0.01 nats is 1% in perplexity.

### 4.4 Benchmarks

Two sets are used. The eight standard tasks below show where a 10M-parameter model stands against published models. A second set, `evals/quick.jsonl`, holds 400 very easy four-choice questions (capitals, basic science, animals, arithmetic, and so on) and exists because the standard tasks sit at chance at this scale. The 50M models score 33 to 35% on it against 25% chance. Its items were written and reviewed by an AI model, not by a person.

`loopmind bench` scores eight zero-shot tasks by log-likelihood, with the prompt formats of lm-evaluation-harness (Gao et al.). Each answer choice is scored by the summed log-probability of its tokens after the context.
- **`acc`** picks the choice with the highest sum.
- **`acc_norm`** divides each sum by the choice's length in bytes.
- **LAMBADA** has a single target word, scored as right when greedy decoding reproduces it.

| Task | Items | Chance | Reported |
| --- | ---: | ---: | --- |
| ARC-Easy (Clark et al., 2018) | 2,376 | 25% | acc_norm |
| ARC-Challenge | 1,172 | 25% | acc_norm |
| PIQA (Bisk et al., 2020) | 1,838 | 50% | acc_norm |
| HellaSwag (Zellers et al., 2019) | 10,042 | 25% | acc_norm |
| SciQ (Welbl et al., 2017) | 1,000 | 25% | acc_norm |
| OpenBookQA (Mihaylov et al., 2018) | 500 | 25% | acc_norm |
| LAMBADA (Paperno et al., 2016) | 5,153 | 0% | acc |
| BLiMP (Warstadt et al., 2020) | 67,000 | 50% | acc |

The summary number is the mean over the eight tasks. At this scale most tasks sit near chance ([Section 5.1](#51-first-results-at-50m-tokens)), so the mean is reported but conclusions rest on held-out loss and on BLiMP. Every looped model is scored at `r` = 1, 2, 4, 8, 16, and 32. Dataset revisions are pinned in `python/fetch_benchmarks.py`.

### 4.5 Instruction tuning

Both 500M models are tuned twice, on two mixes, with the same schedule: 8,000 steps of 16 conversations and a cosine learning rate from 1e-4 to 1e-5.

**General chat mix.** A seeded random sample of 128,000 conversations, 21% of a 600,620-row training split of FABLE's English chat and smol-smoltalk (Ben Allal et al., 2025). Rows are filtered to English answers, and any row that repeats an eval prompt is dropped. MiniMind's data is left out because its licence includes CC-BY-NC. The loss is the mean over answer tokens, so long answers carry most of the weight.

**Quick-question mix.** Tuning teaches a model of this size how to answer, not new facts, so this mix asks short questions whose answers the model read in pretraining ([data.md](data.md#quick-pairs)):

- 56,046 pairs of the form "What is X?" or "Who was X?", each answered by the first sentence of a Simple English Wikipedia article from the pretraining mix;
- 30,000 templated sums, differences, and products of small numbers;
- the general mix's rows whose final answer is at most 128 tokens (181,336 rows).

Any pair that matches a question or an answer of the easy-question set is dropped. That check also found 33 rows of the general mix that repeat a question from the set; they remain in the general mix and are absent from this one. Each row has the same weight in a step, so a one-number answer counts as much as a paragraph. The mix was designed after an independent review of the plan ([notes](../supplementary/research/strategy-review.md)) and before either 500M model existed.

**Scoring.** The tuned models are scored on the same benchmarks, plus FABLE's 2,000 held-out questions in math, logic, science, and JSON ([sft.md](sft.md), [refine.md](refine.md)). The easy-question set is scored three ways: by likelihood in the plain layout, by likelihood in the chat template, and by the answer the model writes. For the last, the model answers each question greedily in at most 32 tokens, and the answer counts if it names the correct choice before any other and ends on its own ([evals/README.md](../evals/README.md)). The second condition was added after a rehearsal on a 50M model, where answers that ran to the limit named the right choice in passing ([sft.md](sft.md#rehearsal-of-the-quick-question-mix)). Likelihood shows what a model prefers among four given answers; the written answer shows what a user would get.

### 4.6 Decision rules

`scripts/whitepaper.sh` makes these choices and records them in `runs/whitepaper/choices.env`. The round-two rules are code: `scripts/whitepaper_select.py`.
1. **Learning rate.** LoopMind (mean 4) trains on 50M tokens at peak 6e-4 and at 3e-4. The rate with the lower final validation loss at `r = 4` is used for every later run.
2. **Loop depth for 500M.** The mean-8 model replaces mean 4 only if its best held-out loss over `r` is lower than mean 4's by at least 0.02 nats. Otherwise mean 4 stays, since it trains faster.

3. **Which ablations carry forward.** A fixed loop count is kept unless it is worse than the default by more than 0.03 nats, because it lets several sequences train in one forward pass. State normalization is adopted if it is better by at least 0.03 and its lead holds late in training (below).
4. **Round two.** A second seed of the no-recurrence model gives the seed gap `d`, and the threshold is `T = max(0.03, 2d)`. The long-run configuration is then chosen factor by factor:
   - 8 active experts replace 2 if the loss is lower at all, since they cost no training time in this implementation;
   - soft or sampled routing, the plain recipe, deep supervision, and the averaged balance loss are each adopted only if they beat the current choice by `T`;
   - a lead counts only if it is present in the in-training validation at steps 1,000 and 1,500 and has not halved between them;
   - of the two plain recipes, 2 loops are preferred unless 4 are better by `T`.

   If the chosen combination was never trained as a whole, it gets one more 50M run and is kept if it is within 0.01 of the best single variant. Otherwise the best single variant is used.
5. **Long runs.** The single-pass baseline trains on 500M tokens first, then the looped model. The baseline is the stronger at 50M of two single-pass models: the chosen model's twin, or the plain no-recurrence model.

The base control was added on 2026-11-29, after the first round-two variant (top-8) had finished and before any other had. That variant differed from the best ablation in two settings at once, and the run that would separate them was missing ([Section 5.4](#54-recipe-ablations)). The control changes no rule. If rule 4 ends at the base, the control is the "one more 50M run" of its last clause.

A second control was added the same day, after the soft-routing run: the state-normalized model run once. Until then the best looped model, which has the norm, was being compared with a no-recurrence model that does not. The control changes no rule; it is the chosen model's twin at 50M tokens if rule 4 ends at state normalization alone, and the twin of whatever is chosen is now trained at 50M tokens before the 500M runs start, not after them.

6. **Equal training time.** Before the 500M runs, the single-pass baseline is trained once more at 50M scale, for as many steps as it runs in the time the looped model took for its 50M tokens. The two speeds are measured back to back just before. The extra steps come from the 500M build of the same sources and mix, with the learning-rate schedule spanning them, and the model is scored on the same 50M validation split. The looped model is called the better use of training time only if its best held-out loss is lower than this run's by `T`. If it is higher by `T`, the paper says the loop costs more time than it is worth at this scale. Anything in between is reported as a tie.

7. **Learning-rate sweep.** The chosen looped model and the single-pass baseline are each trained on 50M tokens at peak rates 1.2e-3 and 2.4e-3, beside the 6e-4 runs that exist, all at seed 42 with the floor at a tenth of the peak. While a model's lowest held-out loss is at the highest rate tried, the next doubling is tried, up to 9.6e-3. A run that diverges counts as the worst. Each model's best rate is the one with the lowest held-out loss over loop counts on the full validation split, and each model's 500M run uses its own best rate. The looped model is said to lead at equal tokens only if its best loss beats the baseline's best by 0.03, and to trail only if it is 0.03 worse. No choice is made until every planned run has a result.

Rule 7 was added on 2026-11-29 at 22:36, after rule 6's result and after the 500M baseline had run for about 50 minutes at 6e-4 (step 3,000 of 15,259, training loss 3.40 at that step). That run was stopped and kept. It is resumed if the sweep picks 6e-4 for the baseline, and otherwise not used. What was known: the equal-time run showed that the 50M runs were limited by their learning rate. What was not known: which model gains more from a higher one. The sweep gives both models the same number of tries. It does not revisit round two: which looped variant is best at a higher rate stays untested. The best rate at 50M tokens may also not be the best at 500M, where the schedule is ten times longer.

**Rule 7's outcome** (2026-11-30): baseline best **4.8e-3 → 3.654**; looped best **2.4e-3 → 3.637** (BLiMP 59.3/60.6/60.9% at that rate). The looped lead is 0.017, short of the 0.03 bar, so neither "lead" nor "trail" is claimed at 50M under this rule. The stopped 6e-4 500M baseline is not resumed.

8. **Two checks between the sweep and the 500M runs.**
   - *Rate against length.* The single-pass model trains on 12.5M tokens (382 steps, 100 of them warmup as everywhere) at half, one, two and four times its best rate from rule 7. If its best rate there is at least twice its best at 50M tokens, the best rate falls as runs get longer, and both 500M runs use a third of their own 50M rate. Otherwise they use it unchanged.
   - *The second-moment average.* Each model trains once more on 50M tokens at its own best rate with AdamW's `beta2` at 0.997, where every run so far used 0.95. A model's 500M run uses 0.997 only if that lowers its best held-out loss by at least 0.02.

Rule 8 was added on 2026-11-29 at 23:01, during rule 7's first run. What was known: the training loss of that run up to step 1,000, which was well below the 6e-4 run's, and no held-out loss. Published studies report that the best rate falls with run length (Mlodozeniec et al., 2025, arXiv 2512.22382; about the inverse square root, so a third for ten times the steps), and that at this batch size a `beta2` of 0.95 is too low (Marek et al., 2025, arXiv 2507.07101; read off a chart, for 30M parameters and 600M tokens). Neither was measured at 10M parameters, so both are tested here. Limits, known in advance: the rates are a factor of two apart and each is one seed; the length check is run on the single-pass model only and its answer applied to both; the two settings are chosen one after the other, though they may interact; and 100 warmup steps are a larger share of a short run.

**Rule 8's outcome** (2026-11-30): horizon best at 1× (4.8e-3 → 4.790) → **`LR500_DIVISOR=1`**. Beta2 0.997 lost for both models (base 3.726 vs 3.654; loop 3.680 vs 3.637) → both keep **0.95**.

**Rule 6's outcome** (2026-11-29, 21:45): the equal-time baseline scored 3.507 against the looped model's 4.089. The loop loses by 0.582, far past the threshold ([Section 5.2](#52-looping-at-equal-parameters)).

Rule 6 was amended once, on 2026-11-29 in the evening, before either probe had run: the probes wait for mains power and a power profile other than power-saver. Median speeds of otherwise similar runs were about 11% lower in power-saver for a single-pass model (28,600 against 32,100 tokens per second) and about 3% lower for a looped one (11,000 against 11,300). The pairs are not controlled, but the direction is clear: a probe taken there would give the baseline too few steps and favor the loop. If that state does not come, the control runs after the 500M runs instead. Its extra training text was also checked against the validation split, by searching for 3,395 windows of 48 tokens: 29 occur in the 500M training split, in 12 of 485 sequences, against 2 in the 50M training split. No validation document was copied; these are duplicated passages in the sources. The effect, if any, favors the baseline.

The probes ran at 20:37 on 2026-11-29, on mains power in the balanced profile with no CPU jobs: 12,755 tokens per second looped and 32,253 for the baseline, a ratio of 2.53, so the baseline gets 3,859 steps (126M tokens). Written before its result: the medians of the full 50M runs (11,323 and 32,057) give a ratio of 2.83, which would have been 4,320 steps. The looped run shared the machine with CPU jobs, so the probe is the cleaner measurement, but it is also the one kinder to the loop. If the looped model leads by only a little, that difference could decide it.

Rule 6 was added on 2026-11-29, before the run it decides. When it was written, the looped model led the single-pass models by 0.049 at equal tokens, and nothing was known about equal time.

Rule 5 was revised on 2026-11-29, after the twin of the likely choice had been trained, and before any 500M run. It first named the twin as the 500M opponent. The twin of the state-normalized model scored 4.179, worse than the plain no-recurrence model's 4.138, so keeping the rule would have measured the looped model against a handicapped single pass. The revision can only make the comparison harder for the looped model.

What the control decides was written on 2026-11-29 while it was at about step 700 of 1,526, before its held-out loss or its validation curve had been read:

- **Fixed loops.** If the control is more than 0.01 worse than state normalization alone, the variants not yet trained drop the fixed loop count and train with a variable one. The two plain recipes keep theirs, since they depend on it. Otherwise the fixed count stays. The 0.01 is the tolerance rule 4 already gives a combination.
- **Width.** The variants not yet trained keep 8 active experts only if the top-8 run has a lower loss than the control, which is rule 4's own test for width. Otherwise they train with 2.

The control then scored 4.205, against 4.089 for state normalization alone, so the fixed loop count was dropped. That left the width test pointing at a base no longer in use: top-8 did beat the control (4.141 against 4.205), but on fixed loops. The width rule was therefore refined once, before any later variant was trained: top-8 is trained again on the new base (state normalization, variable loop count), and the later variants keep 8 experts only if that run beats state normalization alone. Rule 4's width test uses the same run. This costs one more 50M run and keeps every later variant one change away from a model that was trained.

Rules 3 to 5 replaced an earlier rule 3 on 2026-11-28. The earlier rule adopted the single best ablation if it beat the default by 0.02. It was replaced before any round-two variant was trained, but **after** the first ablation (state normalization) was half finished and its partial curve had been looked at; that curve is what prompted the review. The fixed-loop, full-backpropagation, and loop-mean-2 ablations had not started.

Rule 2 was revised once. It first compared benchmark means, with a 0.5-point margin. The first 50M model then scored at chance on seven of the eight tasks ([Section 5.1](#51-first-results-at-50m-tokens)), so a benchmark mean could not separate two 50M models. The rule was changed to held-out loss on 2026-11-28, before the mean-8 model was trained.

## 5. Results

### 5.1 First results at 50M tokens

**Learning rate.** LoopMind (mean 4) ended at validation loss 4.207 at `r = 4` with peak 6e-4, and 4.666 with 3e-4. Every later run uses 6e-4.

**Held-out loss by `r`.** On the full validation split, LoopMind (mean 4) at 50M tokens:

| r | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loss | 4.321 | 4.219 | **4.200** | 4.235 | 4.300 | 4.375 |

Looping helps up to the training mean: `r = 4` is 0.12 nats better than `r = 1`. Past it, loss rises slowly. At `r = 32`, eight times the training mean, it is 0.05 worse than a single pass and the model stays stable.

**Benchmarks.** The same model, best `r` per task in parentheses:

| Task | Chance | r = 1 | r = 4 | Best |
| --- | ---: | ---: | ---: | ---: |
| BLiMP | 50.0 | 54.5 | 55.9 | 55.9 (4) |
| ARC-Easy | 25.0 | 28.5 | 29.0 | 29.1 (2) |
| PIQA | 50.0 | 51.9 | 51.7 | 51.9 (1) |
| HellaSwag | 25.0 | 25.5 | 25.5 | 26.0 (32) |
| SciQ | 25.0 | 25.0 | 25.1 | 25.4 (2) |
| ARC-Challenge | 25.0 | 24.4 | 23.5 | 24.4 (1) |
| OpenBookQA | 25.0 | 21.8 | 21.0 | 22.2 (2) |
| LAMBADA | 0.0 | 0.1 | 0.1 | 0.1 |

After 50M tokens the model is at or near chance on everything but BLiMP and, slightly, ARC-Easy. BLiMP moves with `r` the way the loss does: best at `r = 4`. As a check on the scorer, single BLiMP categories range from 75% on determiner–noun agreement to 24% on existential-*there* quantifiers. A category far below chance is a consistent wrong preference, not noise.

### 5.2 Looping at equal parameters

At 50M tokens, on the full validation split:

| Model | Held-out loss | Training tokens/s |
| --- | ---: | ---: |
| LoopMind (mean 4), best `r` (4) | 4.200 | 11,700 |
| LoopMind (mean 4), `r = 1` | 4.321 | |
| No recurrence | **4.138** | **26,000** |

With the same parameters and the same tokens, the model without recurrence is 0.062 nats better than LoopMind at its best loop count, and trains 2.2 times faster. It led at every validation from step 200. This is one seed at 5 tokens per parameter; the second seed and the 500M pair test whether it holds. [next-steps.md](next-steps.md) lists the recipe ablations that would separate the idea from its implementation.

On BLiMP the two are level: 56.0% without recurrence, 55.9% for LoopMind at `r = 4`. On the other benchmarks both are at chance.

**With the state normalized, the order reverses.** The ablations of [Section 5.4](#54-recipe-ablations) found one change that matters, and the same comparison with it reads:

| Model | Held-out loss | Training tokens/s |
| --- | ---: | ---: |
| Looped, state normalized, best `r` (4) | **4.089** | 11,300 |
| Looped, state normalized, `r = 1` | 4.217 | |
| The same model trained to run once | 4.179 | **31,900** |
| No recurrence, no norm (from above) | 4.138 | 26,000 |

![Validation loss of three models minus the no-recurrence model's, while training](figures/fig-curves-50m.svg)

*Figure 1. Validation loss during training, minus the no-recurrence model's at the same step; below zero is better. These are the in-training readings on 64 sequences, so the end points differ from the full-split numbers in the table. The original design and the normalized model run once stay behind throughout. The looped model with a normalized state starts level, passes the no-recurrence model at about 29M tokens, and is still pulling away when training ends.*

- The looped model is 0.090 better than its exact twin, and 0.049 better than the best model here that runs once.
- Its lead was still growing at the end of training (Figure 1), which is a reason to expect it to hold or widen at 500M tokens, though not evidence that it will.
- Run once, it is worse than its twin (4.217 against 4.179), as before: a model trained to loop gives up some single-pass quality.
- It still costs 2.3 to 2.8 times the training time per token. At equal training time the single-pass models see more than twice the tokens, and this comparison does not credit them for that.
- One run of each. Two seeds of the no-recurrence model differ by 0.003; the looped model's own seed spread is in [Section 5.7](#57-seed-spread).

**At equal training time, the loop loses.** This is rule 6 of [Section 4.6](#46-decision-rules), written before the run.

| Model | Held-out loss | BLiMP |
| --- | ---: | ---: |
| Looped, state normalized, 50M tokens | 4.089 | 57.0% |
| Single pass, 50M tokens | 4.138 | 56.0% |
| Single pass, 126M tokens (equal time) | **3.507** | 59.8% |

- The single-pass model is ahead by 0.582, nineteen times the threshold. Rule 6's verdict: the loop costs more time than it is worth at this scale.
- The doubts recorded before the result all point the same way. The other speed ratio would have given the baseline more steps. Its logged training took 66 minutes against the looped model's 75, so it had less time, not more. The text its extra data shares with the validation split is under 1% and could account for a few hundredths at most. Its training loss (3.45 over the last 100 steps) agrees with its held-out loss.
- **Part of the gap is the schedule, not the data.** For the first 850 steps the equal-time run and the 50M run of the same model have the same training loss to within 0.03. They separate as the 50M run's learning rate decays: by 0.09 at step 1,000, 0.15 at 1,200, and 0.24 at 1,400, where both have seen about 47M tokens. A run that stops being allowed to learn while it is still improving fast is cut short, not finished.
- **So the 50M comparisons were made at too low a learning rate.** Going from 3e-4 to 6e-4 was worth 0.46 nats, and no higher rate was tried. Every model here shares the problem, the looped one included, and which models it hurts most is unknown. The lead of 0.049 at equal tokens is smaller than the effect of a setting that was never tuned, and so are nearly all the differences in [Section 5.4](#54-recipe-ablations).

### 5.3 Shared and unshared depth at equal compute

At 50M tokens, on the full validation split. Each model does 10 layer passes per token.

| Model | Parameters | Held-out loss | BLiMP | Training tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Unshared, 10 layers | 30.0M | **3.991** | 56.9% | 10,100 |
| Looped, state normalized, `r = 4` | 9.91M | 4.089 | 57.0% | 11,300 |
| LoopMind as designed, `r = 4` | 9.91M | 4.200 | 55.9% | 11,700 |

- With the same compute per token, ten distinct layers beat the best looped model here by 0.098 nats. Sharing the core saves two thirds of the parameters and costs that much loss.
- State normalization closed about half of the gap the original design left (0.209 down to 0.098).
- This compares compute, not parameters. A 30M-parameter model is a different size class, and at 50M tokens it has seen under two tokens per parameter. The 500M runs do not include it, so this is the only reading of question 2 the paper has.
- The speed figures are close because every row does 10 layer passes. The state-normalized run shared the machine with CPU analysis jobs, which cost some speed ([Section 6](#6-limitations)).

### 5.4 Recipe ablations

Held-out loss at 50M tokens on the full validation split.

| Model | r = 1 | r = 2 | r = 4 | r = 8 | r = 16 | r = 32 | BLiMP at r = 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoopMind as designed | 4.321 | 4.219 | **4.200** | 4.235 | 4.300 | 4.375 | 55.9% |
| No recurrence | **4.138** | | | | | | 56.0% |
| State normalization | 4.217 | 4.129 | **4.089** | 4.108 | 4.148 | 4.162 | 57.0% |
| Fixed loop count of 4 | 4.869 | 4.329 | **4.165** | 4.253 | 4.423 | 4.591 | 57.4% |
| Full backpropagation, cap 8 | 4.328 | 4.220 | **4.195** | 4.224 | 4.291 | 4.375 | 57.1% |
| Loop mean 2 | 4.221 | **4.188** | 4.216 | 4.290 | 4.392 | 4.498 | 57.6% |

![Held-out loss by loop count for four training recipes at 50M tokens](figures/fig-recipe-50m.svg)

*Figure 2. Held-out loss by loop count at inference, for the original design, each of two ablations, and the two together (from the round-two control below). The dashed line is the same parameters run once. Only the state-normalized model with a variable loop count goes below it.*

- **Normalizing the state turns the result around.** With `s = RMSNorm(Core(s) + e)`, the looped model reaches 4.089: 0.111 better than without it, and 0.049 better than the same parameters run once. It cost 256 parameters. The lead appeared after step 300 of 1,526 and grew.
- **It also flattens the loop curve.** At `r = 32` the normalized model is 0.073 above its best; the original was 0.175 above. Its best is still at the training mean.
- **A fixed loop count buys accuracy at that count and loses the dial.** It is 0.035 better at `r = 4` and far worse everywhere else (4.869 at `r = 1`).
- **Backpropagating through every pass changed nothing** at a mean of 4 loops. Truncation to the last 4 passes is not what held the model back.
- **Fewer loops in training gave about the same best loss** (4.188 at `r = 2`), at a little over half the training time, and a model that degrades faster when looped more.
- These are single seeds of each looped variant. Two seeds of the no-recurrence model differ by 0.003 ([Section 5.7](#57-seed-spread)), so the 0.049 lead of the normalized looped model over it is well outside that spread. The no-recurrence model in this table has no state norm. Given one, it scores 4.179 (round two, below), so the looped model leads its exact twin by 0.090.

Under rule 3, round two started with both a fixed loop count of 4 and state normalization in every variant. Those two had been trained apart, never together. Round two tested the combination and it failed, as the next table shows.

**Round two, in progress.** One run each, 50M tokens. The first two rows are ablations, repeated for comparison.

| Variant | r = 1 | r = 2 | r = 4 | r = 8 | r = 16 | BLiMP at r = 4 | Easy questions at r = 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| State normalization alone (variable loops) | 4.217 | 4.129 | **4.089** | 4.108 | 4.148 | 57.0% | |
| Fixed loops alone | 4.869 | 4.329 | **4.165** | 4.253 | 4.423 | 57.4% | |
| State normalization, run once (no loop) | **4.179** | | | | | 56.5% | 32.0% |
| Top-8 with state normalization, run once (no loop) | **4.161** | | | | | 57.7% | 35.0% |
| Control: fixed loops and state normalization | 4.563 | 4.331 | **4.205** | 4.305 | 4.494 | 55.6% | 32.8% |
| Top-8, fixed loops, state normalization | 4.491 | 4.264 | **4.141** | 4.245 | 4.478 | 58.3% | 35.0% |
| Top-8, state normalization (variable loops) | 4.208 | 4.129 | **4.090** | 4.104 | 4.144 | 58.9% | 33.0% |
| Soft routing, state normalization (variable loops) | 4.251 | 4.175 | **4.139** | 4.151 | 4.191 | 57.1% | 32.8% |
| Plain recipe, fixed 4 loops | 5.007 | 4.431 | **4.221** | 4.401 | 5.013 | 55.2% | 33.8% |
| Plain recipe, fixed 2 loops | 4.388 | **4.128** | 4.312 | 4.889 | 5.947 | 56.9% (r = 2) | 34.2% (r = 2) |
| Deep supervision, state normalization | 4.194 | 4.137 | **4.112** | 4.136 | 4.181 | 57.3% | 34.0% |
| Sampled routing in training, state normalization | 4.264 | 4.201 | **4.176** | 4.194 | 4.222 | 57.4% | 31.2% |
| Averaged balance loss, state normalization | 4.213 | 4.130 | **4.092** | 4.110 | 4.147 | 57.1% | 31.5% |

- **The norm helps only with the loop.** The state-normalized model run once reaches 4.179. That is 0.041 worse than the no-recurrence model without the norm (4.138) and 0.090 worse than the same model looped (4.089). It trailed the plain no-recurrence model at steps 1,000 and 1,500 too (4.333 against 4.299, 4.185 against 4.146). So the looped model's lead does not come from the 256 extra parameters or from normalizing as such. A likely reason, not measured here: on one pass the norm rescales a state that needed no rescaling, while over several passes it keeps the state from growing as the input is added back each time.
- **The two ablations that each helped do not combine.** Alone, a fixed loop count improved the best loss by 0.035 and state normalization by 0.111. Together they reach 4.205, no better than the original design (4.200) and 0.116 worse than state normalization alone. The control trailed state normalization alone at step 1,000 (4.378 against 4.292) and at step 1,500 (4.211 against 4.111), so this is not a late accident. These are single runs; the gap is about 40 times the seed gap of the no-recurrence model.
- **We do not know why.** One reading: a variable loop count makes every pass produce a state the coda can read, and normalization makes those states comparable in scale, so the two work together; a fixed count removes the first half. The loop curves fit that reading. With a variable loop count, loss at `r = 1` is 0.12 to 0.13 above the best, normalized or not; with a fixed count it is 0.358 above with normalization and 0.704 without. Nothing here tests it.
- **Fixed loops are dropped.** Rule 3 kept them because they let several sequences share a forward pass. Measured, two sequences per pass trained at 9,690 tokens per second against 11,326 for one, and four did not fit in memory. With no speed to gain and 0.116 lost beside state normalization, the remaining variants train with a variable loop count ([Section 4.6](#46-decision-rules)).
- **Eight active experts helped on the fixed-loop base** by 0.064 (4.141 against 4.205), and still ended 0.052 behind state normalization alone.
- **On the base now in use, width makes no difference.** With state normalization and a variable loop count, eight active experts reach 4.090 and two reach 4.089, and the two loop curves agree to within 0.01 at every `r`. Rule 4 takes eight only if the loss is lower, so the later variants and the paper's active-parameter count stay at two. Routing four times as many experts per token bought nothing here; the 0.064 it bought on the fixed-loop base looks like a repair of that base, not a general gain.
- **Soft routing is worse than the hard cut.** Weighting all 32 experts by their router probability, with no top-2 cut, reaches 4.139: 0.050 worse than the same model with hard top-2 routing, at every loop count, and behind it at steps 1,000 and 1,500 of training. It trained a third faster in this implementation (15,200 tokens per second against 11,300), since it skips the selection. The weight study found that hard routing makes the model discontinuous in its weights and suggested this might hold training back ([weight-study.md](weight-study.md)). This run tested the simplest remedy and it did not help: the discontinuity is not what limits the looped model here, or a dense mixture loses more than a smooth surface gains.
- **The plain recipe at 4 loops is the worst looped model so far.** With no re-injection of the input, residual branches halved, and a fixed 4 loops, loss is 4.221 at `r = 4`: behind the original design (4.200) and 0.132 behind state normalization. Away from 4 loops it falls apart (5.007 at `r = 1`, 5.013 at `r = 16`), as expected of a model with no input to hold on to. This is the recipe at 2 active experts, since width was dropped after the retest; the papers it comes from use more.
- **At 2 loops the plain recipe does much better, and still does not win.** With full backpropagation through both passes it reaches 4.128 at `r = 2`. That is level with state normalization at 2 loops (4.129) and 0.039 behind it at its best. Rule 4 asks for a lead of 0.03, so it is not adopted. It is also 0.010 ahead of the no-recurrence model, within the threshold, so on this evidence two plain loops are worth about as much as one pass. It trained at about 20,000 tokens per second when the machine was not throttling, against 26,000 for a single pass, so it is the cheapest looped model here. Like the 4-loop version it is unusable at any other loop count (5.947 at `r = 16`).
- **A loss on an earlier pass does not help.** Adding half-weighted supervision of one randomly chosen earlier pass reaches 4.112, 0.023 behind state normalization alone. It led slightly early in training (4.862 against 4.886 at step 500), was level by step 1,000, and behind at step 1,500 (4.128 against 4.111). It did make the model better at one loop (4.194 against 4.217), which is what supervising earlier passes is for, at the cost of its best. It also trained about 10% slower.
- **Sampled routing is worse still.** Adding Gumbel noise to the router scores in training (scale 0.5, which draws experts in proportion to the square of their probability; scale 1 would draw in proportion to the probability itself and was not tried), and routing without noise at inference, reaches 4.176: 0.087 behind hard routing, behind at steps 1,000 and 1,500 too (4.365 and 4.200, against 4.292 and 4.111). With soft routing, this was the second test of whether the routing discontinuity holds training back. Both remedies made the model worse. A likely part of the cost here is the mismatch between noisy routing in training and clean routing at inference, which this run cannot separate from the rest.
- **Width helps a single pass a little and the loop more.** Run once, eight active experts reach 4.161, 0.018 better than two (4.179). Looped, they reach 4.090, so the loop is worth 0.071 at that width against 0.090 at two experts. The loop's gain does not come from a narrow core that more experts would fix.
- **The balance loss's weight does not matter here.** The looped model sums the expert-balance penalty over its passes, so it carried about four times the no-loop model's. Averaging it over passes cut the logged penalty from 0.081 to 0.021 and changed nothing else: 4.092 against 4.089, level at steps 1,000 and 1,500 (4.288 and 4.114, against 4.292 and 4.111), and the same loss at every loop count to within 0.004. The asymmetry the review found is real but harmless at this coefficient.
- BLiMP ranges from 55.2% to 58.9% across these runs and the easy-question scores differ by two points on 400 items. Neither separates the models; two seeds of one model differ by 1.1 BLiMP points.

The plain-addition re-injection was this project's own simplification of the design it follows ([architecture.md, Decision 3](architecture.md#decision-3-add-the-input-back-in-on-every-pass)). The result says that simplification was the largest single cause of the looped model's deficit.

### 5.5 More loops at inference

Held-out loss at 50M tokens, on the full validation split:

| Trained with | r = 1 | r = 2 | r = 4 | r = 8 | r = 16 | r = 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loop mean 4 | 4.321 | 4.219 | **4.200** | 4.235 | 4.300 | 4.375 |
| Loop mean 8 | 4.568 | 4.359 | 4.272 | **4.257** | 4.287 | 4.337 |
| Loop mean 2 | 4.221 | **4.188** | 4.216 | 4.290 | 4.392 | 4.498 |
| Loop mean 4, state normalized | 4.217 | 4.129 | **4.089** | 4.108 | 4.148 | 4.162 |

- **The best loop count follows the training mean.** Each model is best at the mean it trained with, 4 and 8.
- **Past its mean, each model degrades slowly and stays stable.** The mean-8 model at `r = 32` is 0.08 worse than at its best.
- **Training deeper did not help at this budget.** The mean-8 model's best loss is 0.057 worse than the mean-4 model's, and it is much worse at few loops (0.25 at `r = 1`). It also trained slower, at 8,100 tokens/s against 11,700, though part of that gap is other jobs sharing the CPU during its run. Under rule 2, mean 4 stays for the 500M run.
- **The same holds at a mean of 2 and with the state normalized.** Four models, four training means, and each is best at its own.
- **Normalizing the state makes extra loops nearly free, not useful.** At eight times its training mean the normalized model is 0.073 above its best, against 0.175 for the same model without the norm. Its loss at `r = 8` is within 0.02 of its best. That is a model that tolerates more loops, not one that improves with them.
- **No model gains from loops beyond what it trained with.** At 50M tokens, the loop count is not a dial that buys accuracy at inference.

### 5.6 500M tokens

**Baseline (no recurrence), finished.** Peak LR 4.8e-3, beta2 0.95, micro-batch 1. Train loss 2.989. Held-out on 960 sequences of the 500M mix: **r1 2.983**. Benchmark mean **38.2%** (BLiMP **66.8%**); easy-question set **36.5%**.

**LoopMind (state_norm), finished.** Peak LR 2.4e-3, beta2 0.95. Train loss 3.024. Held-out on 960 sequences: r1 **3.087**, r2 2.955, **r4 2.912**, r8 2.918, r16 2.926, r32 2.929. Best (`r4`) is **0.071** below the baseline's r1 **2.983** (clears the 0.03 bar). Benchmark mean by `r`: r1 37.8%, r2 38.6%, **r4 38.7%**, r8 38.5%, r16 38.5%, r32 38.5% (best **38.7%** vs baseline **38.2%**). BLiMP by `r`: r1 65.6%, r2 68.5%, **r4 69.2%**, r8 69.2%, r16 69.1%, r32 68.9% (vs baseline **66.8%**). Easy-question set: r1 **37.0%**, r2 36.0%, r4 35.2%, r8 33.2%, r16 34.5%, r32 34.2% (baseline **36.5%** at r1). Mean and BLiMP both peak near the training mean; the easy set does not improve past `r = 1`. Learning curves from checkpoints are in progress.

### 5.7 Seed spread

Two seeds of the no-recurrence model at 50M tokens, differing in initialization, data order, and nothing else:

| Seed | Held-out loss | BLiMP |
| ---: | ---: | ---: |
| 42 | 4.138 | 56.0% |
| 7 | 4.141 | 57.1% |

The losses differ by 0.003, so the threshold of [Section 4.6](#46-decision-rules) is its floor, `T = 0.03`. BLiMP differs by 1.1 points between seeds, which is as large as most BLiMP differences between models in this paper: at 50M tokens BLiMP cannot rank them.

**[pending]** A second seed of the chosen looped model.

### 5.8 After instruction tuning

**[pending]** Benchmarks, FABLE held-out scores, and chat samples for both SFT models.

## 6. Limitations

- **Departures from the source designs.** LoopMind as first designed re-injects the input by plain addition with no normalization of the state, where Huginn uses a learned layer and a norm. The state-normalized variant adds the norm and not the learned layer. It keeps 2 of 32 experts active, where MoEUT keeps 12 to 24. It trains with a mean of 4 loops through the last 4, where Huginn used 32 and 8. A negative result here is a result about this configuration, not about recurrent depth in general. The sources' own settings, checked against the papers, are in [the research notes](../supplementary/research/looped-moe-training.md#1-fact-check).
- **Few seeds.** So far only the no-recurrence model has a second seed, and that gives the run-to-run spread; the chosen looped model gets its second in [Section 5.7](#57-seed-spread). Every other 50M result is one run. Differences smaller than the spread, often a point or two on these benchmarks, are noise.
- **Tokens are fixed, not compute.** Comparisons hold the token count fixed. LoopMind at `r = 4` spends about 2.5 times the training compute per token of the no-recurrence model, which is why the unshared model, matched on compute, is included.
- **The mixture of experts is not isolated.** Every model here has the same 32 experts in its core, so the paper compares looping with not looping, and never experts with no experts. Experts hold 6.3M of the 9.9M parameters. A core with an ordinary feed-forward block of the same size was not trained, and neither was one with the same active width and no routing. Two results bear on it only indirectly: routing eight experts per token instead of two changed nothing, and replacing the hard cut with a soft mixture of all 32 made the loss worse.
- **The learning rate is at the edge of its grid.** Two rates were tried, on one model, and the higher one was kept. [Section 5.2](#52-looping-at-equal-parameters) shows that the 50M runs were still limited by it. Rankings of variants that differ by less than a few tenths may not survive a proper sweep.
- **Unequal tuning.** The learning rate was chosen on the looped model and used for every run. Nine further looped variants were then tried, and only the best is carried forward, while the single-pass model was never tuned. Every choice used the same 50M validation split that the 50M results are reported on. Both facts favor the looped model, and the seed gap does not measure either. The 500M runs are scored on their own, larger split, which removes the second but not the first.
- **Near-chance tasks.** After 50M tokens, seven of the eight benchmarks are at or near chance, so the 50M comparisons rest on held-out loss and BLiMP. Lower loss does not by itself show better answers.
- **Short SFT.** The instruction tuning is 8,000 steps over a sample of two English datasets. FABLE's held-out questions favor its own answer formats.
- **Some speed figures are low.** From the mean-8 run on, CPU analysis jobs ([weight-study.md](weight-study.md)) ran beside training and cost it roughly 15% of its speed. Training-speed figures for those runs are not comparable with the first three. The laptop also clocks its CPU down when it overheats, which showed as one 20-minute stretch at under half speed during the 2-loop plain run and as shorter dips before it; `scripts/thermal_guard.sh` now pauses the analysis jobs when that happens. None of this changes a loss: every run sees the same tokens in the same order.
- **Laptop hardware.** Throughput figures come from one laptop GPU in f32, with batch-1 micro-steps, because each sequence has its own `r`. They do not reflect what the architecture could reach on server hardware.

## 7. Reproducing

```bash
cargo build --release -p loopmind --features cuda
./target/release/loopmind prepare-pretrain --config configs/whitepaper/data-mix50m.toml
./target/release/loopmind prepare-pretrain --config configs/data-500m.toml
./target/release/loopmind prepare-sft --config configs/whitepaper/data-sft.toml
./target/release/loopmind prepare-sft --config configs/whitepaper/data-sft-quick.toml
python python/fetch_benchmarks.py --out data/bench
mkdir -p data/bench-quick && cp evals/quick.jsonl data/bench-quick/quick.jsonl
setsid nohup scripts/whitepaper.sh > /dev/null 2>&1 &
scripts/thermal_guard.sh start     # only if CPU jobs run beside training
python3 scripts/status.py          # where it is, and the results so far
```

Data preparation needs Python with `datasets` installed and downloads from Hugging Face at pinned revisions ([data.md](data.md)).

The pipeline resumes where it stopped when run again; a training run restarts from its last checkpoint, every 250 steps at 50M tokens. To stop everything cleanly, for a reboot for example, use `scripts/pause_all.sh`, and `scripts/resume_all.sh` afterwards. After a laptop suspend, CUDA can fail until the NVIDIA driver is reloaded (`sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm`, after stopping any other program that holds the GPU) or the machine reboots. While CUDA is down, the pipeline waits, checking every 5 minutes.

The choices the rules made are in `runs/whitepaper/choices.env`, and `scripts/test_whitepaper_select.py` checks the rules themselves against made-up results. Every run's metrics are in `runs/<run>/metrics.jsonl`. Benchmarks and held-out losses are in `runs/bench/`, and the results tables and figures in `runs/whitepaper/results.md`, with the figures copied to `docs/figures/`.

## References

- Ben Allal, L., Lozhkov, A., Penedo, G., Wolf, T., and von Werra, L. (2024). Cosmopedia. Hugging Face.
- Ben Allal, L., et al. (2025). SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model. arXiv:2502.02737.
- Biderman, S., et al. (2023). Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. ICML.
- Bisk, Y., et al. (2020). PIQA: Reasoning about Physical Commonsense in Natural Language. AAAI.
- Clark, P., et al. (2018). Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. arXiv:1803.05457.
- Csordás, R., Irie, K., Schmidhuber, J., Potts, C., and Manning, C. D. (2024). MoEUT: Mixture-of-Experts Universal Transformers. NeurIPS.
- Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., and Kaiser, Ł. (2019). Universal Transformers. ICLR.
- Eldan, R., and Li, Y. (2023). TinyStories: How Small Can Language Models Be and Still Speak Coherent English? arXiv:2305.07759.
- Fedus, W., Zoph, B., and Shazeer, N. (2022). Switch Transformers. JMLR.
- Gao, L., et al. A framework for few-shot language model evaluation (lm-evaluation-harness). EleutherAI.
- Geiping, J., et al. (2025). Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach. arXiv:2502.05171.
- Lan, Z., et al. (2020). ALBERT: A Lite BERT for Self-supervised Learning of Language Representations. ICLR.
- Mihaylov, T., Clark, P., Khot, T., and Sabharwal, A. (2018). Can a Suit of Armor Conduct Electricity? A New Dataset for Open Book Question Answering. EMNLP.
- Paperno, D., et al. (2016). The LAMBADA dataset: Word prediction requiring a broad discourse context. ACL.
- Penedo, G., et al. (2024). The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. NeurIPS Datasets and Benchmarks.
- Shazeer, N., et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR.
- Warstadt, A., et al. (2020). BLiMP: The Benchmark of Linguistic Minimal Pairs for English. TACL.
- Welbl, J., Liu, N. F., and Gardner, M. (2017). Crowdsourcing Multiple Choice Science Questions. W-NUT.
- Zellers, R., et al. (2019). HellaSwag: Can a Machine Really Finish Your Sentence? ACL.
