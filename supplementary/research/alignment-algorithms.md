# Algorithms for changing a small model's behavior on purpose

A literature review for the 10M-parameter looped model. Sources were opened in November 2026. A line marked "(derivation)" is a chain-rule consequence I worked out from a cited formula; it is not a claim from a paper and should be checked numerically before use.

## Summary

1. There are three places to intervene: the weights (families A, B, C, D, G, H), the hidden activations (family E), and the decoding step (family F).
2. Families B, C, D, F, H and most of G can be built now from weights, log-probability gradients and logits.
3. These need activation hooks: all of E, ROME/MEMIT/AlphaEdit in their published form, RMU, and PPLM.
4. The literature's recurring result matches what was measured here: fixing the target examples is easy; generalizing and not damaging everything else is the hard part.
5. Methods that preserve other behavior come in three strengths: weight distance (L-infinity clamp, L2-SP, EWC), gradient geometry (A-GEM, PCGrad, OGD), and function distance (KL to the original model, replay).
6. Margin objectives, including DPO and this project's contrast-pair margin, can widen the margin while the correct answer becomes less likely. Report both numbers.
7. Many edits in sequence accumulate damage, first slowly and then abruptly.
8. Unlearning methods mostly suppress output; a few steps of further training often bring the behavior back.
9. Evidence on very small models is thin. The smallest verified cases are a 28M TinyStories model (unlearning), GPT-Neo 125M (unlearning, worse than larger models) and GPT-2 small (task vectors, weaker than larger models). Nothing was found at 10M for editing, steering, or task arithmetic.
10. In this model "after the last router" means the coda only: core weights are shared by every loop iteration, and the tied embedding feeds the first router. Every gradient method below is first-order and inherits the routing-flip failure.

## Ranked shortlist (weights, gradients and logits only)

1. **Gradient projection against a retain gradient (A-GEM).** One extra gradient per step removes the part of the edit that raises held-out loss to first order, which is the exact side effect already measured.
2. **Distance-constrained edit on coda weights (L-infinity clamp, or an EWC penalty).** It is the standard editing baseline, costs nothing extra per step, and the clamp gives one dial to trade efficacy against damage.
3. **KL anchor by sampling from the original model (Learning without Forgetting).** It constrains the output distribution, not the weights, and needs only log-probability gradients of sampled tokens.
4. **Logit-space contrast of two models (DExperts form).** It turns any weight edit into a strength dial that cannot flip routing, and gives a no-weight-change baseline.
5. **Fisher-masked sparse edit.** It tests directly which choice of weights minimizes side effects, using squared gradients the tools already produce.

Cheap extras: task-vector negation from existing fine-tuned checkpoints (D), and NPO in place of plain gradient ascent when a behavior is being removed (G).

## Method table

| Method | Changes | Needs | Data | Main risk |
|---|---|---|---|---|
| Constrained fine-tune (FT+L) | weights | gradients | edit examples | overfits the edit examples |
| ROME / MEMIT / AlphaEdit | one or a few MLP matrices | activations | edit facts, key covariance from text | damage from many edits; weak ripple effects |
| MEND | weights, through a trained editor | gradients, editor training | edits, paraphrases, locality examples | editor training cost |
| EWC / L2-SP | weights | gradients | held-out text for Fisher | weight distance is a poor proxy for behavior |
| KL anchor / LwF / replay | weights | gradients | text, or samples from the original model | anchors only where it is sampled |
| A-GEM / PCGrad | weights | gradients | retain batch | guarantee is first-order only |
| OGD | weights | gradients | stored gradients | memory: one full gradient per stored example |
| LoRA / O-LoRA | low-rank weight update | gradients | task data | learns less than full fine-tuning |
| Fisher mask / LT-SFT / diff pruning | sparse subset of weights | gradients | task data | mask chosen for the task, not for safety |
| Task vectors / TIES | weights, by arithmetic | weights only | fine-tuned checkpoints from one start point | weaker on small models |
| ActAdd / CAA / RepE | activations | activations | 1 to 1,000 contrast pairs | capability loss at high strength |
| SAE feature steering | activations | activations, trained SAE | large activation dataset | loses to simple baselines |
| CFG | decoding | logits only | a conditioning or negative prompt | needs a model that follows prompts |
| Contrastive decoding | decoding | logits only | a weaker "amateur" model | penalizes correct easy tokens without the plausibility mask |
| DExperts | decoding | logits only | expert and anti-expert models | fluency loss at high alpha |
| PPLM | activations at decode time | activations and their gradients | attribute model | slow; needs hooks |
| Gradient ascent / gradient difference | weights | gradients | forget set, retain set | collapse into gibberish |
| NPO | weights | gradients | forget set, reference log-probs | still reversible by relearning |
| RMU | weights of 3 layers | activations | forget and retain text | undone by 10 unrelated examples |
| DPO | weights | gradients | preference pairs, reference model | likelihood displacement |

## A. Knowledge and model editing

**What it changes.** Weights, usually the output matrix of one MLP, treated as a memory that maps a key `k` (the MLP's hidden activation at the subject token) to a value `v`.

**ROME** (https://arxiv.org/abs/2202.05262):

1. Choose a layer. Compute `k*` as the average key at the last subject token, over the prompt prefixed with about 50 short generated texts.
2. Find `v*` by optimizing a vector substituted for the MLP output: minimize `-log P[new object | prompt]` plus a KL term that keeps predictions for "{subject} is a" unchanged.
3. Estimate `C = K K^T`, the uncentered covariance of keys over Wikipedia text.
4. Apply a rank-one update:

```text
W_new = W + L (C^-1 k*)^T        L = (v* - W k*) / ((C^-1 k*)^T k*)
```

**MEMIT** (https://arxiv.org/abs/2210.07229) edits many facts at once across several layers. Each layer `l` of the chosen range (top layer `L`) takes a share `(z_i - h_i^L)/(L - l + 1)` of the residual; layers are updated bottom-up, recollecting activations after each. Per layer:

```text
D = R K1^T (C0 + K1 K1^T)^-1     R = M1 - W0 K1     C0 = lambda * E[k k^T]   (lambda ~ 1.5e4)
```

It reports up to 10,000 edits on GPT-J.

**AlphaEdit** (https://arxiv.org/abs/2410.02355) projects the update onto the null space of preserved keys. Take the eigenvectors of `K0 K0^T` with eigenvalue below `1e-2` as `U`, set `P = U U^T`, and add to `W`:

```text
D = R K1^T P (Kp Kp^T P + K1 K1^T P + I)^-1        (Kp = keys of earlier edits)
```

**MEND** (https://arxiv.org/abs/2110.11309) trains small editor networks that turn a fine-tuning gradient into a better update, using the fact that one example's gradient for a weight matrix is rank one, `delta u^T`. Training loss: `0.1 * L_edit + KL(p_old(.|x_loc) || p_new(.|x_loc))`.

**Constrained fine-tuning** (https://arxiv.org/abs/2012.00363): minimize the loss on the edit examples subject to `||theta - theta0||_inf <= delta`, by clamping after every optimizer step. ROME's FT+L baseline is this on one layer, with `eps = 5e-4` for GPT-2 XL. Tuning only the first or only the last block beat tuning everything.

**Metrics** (CounterFact, 21,919 records, from the ROME paper): efficacy = fraction of edits where `P[new] > P[old]`; paraphrase score = the same on reworded prompts; neighborhood score = fraction of nearby subjects where the old answer still wins. The headline score is their harmonic mean. MEND reports edit success and "drawdown" (perplexity or accuracy loss elsewhere).

**Failure modes.** Related facts are not updated consistently (RippleEdits, https://arxiv.org/abs/2307.12976). Sequential ROME and MEMIT edits forget gradually and then collapse (https://arxiv.org/abs/2401.07453). Editing lowers general task ability (https://arxiv.org/abs/2401.04700); even one edit can collapse a model, and perplexity tracks that damage (https://arxiv.org/abs/2402.09656). Where causal tracing locates a fact does not predict the best layer to edit (https://arxiv.org/abs/2301.04213).

**Small models.** The smallest in the papers opened were BERT-Base (110M) for constrained fine-tuning and GPT-2 XL for ROME and AlphaEdit.

**Applies here?** Constrained fine-tuning is implementable now: a few dozen gradient calls per edit, coda weights only. ROME, MEMIT and AlphaEdit need keys and values, so they need hooks. A hook-free route may exist (derivation): the gradient of a final-position log-probability with respect to the coda's MLP output matrix is exactly rank one, so its top right singular vector is the key direction, and keys gathered over many prompts would give AlphaEdit's `P`. MEND needs a training set of edits and is low priority. Routing: the linear-memory assumption fits the coda; inside the core an expert edit reaches only tokens routed to that expert and then alters routing in later loop iterations.

## B. Preserving other behavior while fine-tuning

**EWC** (https://arxiv.org/abs/1612.00796) penalizes movement of weights that matter to the old task:

```text
L(theta) = L_new(theta) + sum_i (lambda/2) F_i (theta_i - theta0_i)^2
F_i = (1/N) sum_n ( d log p(y_n|x_n) / d theta_i )^2        (empirical Fisher, https://arxiv.org/abs/2111.09839)
```

**L2-SP** (https://arxiv.org/abs/1802.01483) is the same with `F_i = 1`: `(alpha/2) ||w - w0||^2`. Its authors tried the Fisher-weighted version and found no significant gain in their transfer setting.

**Learning without Forgetting** (https://arxiv.org/abs/1606.09282) records the original model's outputs on the new data and adds a distillation loss toward them (temperature 2), so no old data is needed. The language-model form is a KL anchor, `KL(p_old || p_new)` on reference text, which MEND and TOFU both use.

**Replay** mixes stored old examples into each batch; a tiny memory already beats specialized methods (https://arxiv.org/abs/1902.10486).

**A-GEM** (https://arxiv.org/abs/1812.00420), with `g` the edit gradient and `g_ref` the gradient on a batch of retained data (both gradients of losses to be decreased, or both of log-probabilities to be increased):

1. Compute `g` and `g_ref`.
2. If `g . g_ref >= 0`, use `g`.
3. Otherwise use the projection:

```text
g' = g - (g . g_ref / g_ref . g_ref) g_ref
```

**PCGrad** (https://arxiv.org/abs/2001.06782) applies the same projection pairwise among several task gradients, in random order, and sums the results. GEM, the predecessor, solves a quadratic program with one constraint per old task.

**OGD** (https://arxiv.org/abs/1910.07104) stores gradients of the model's *logits* (not the loss) on old examples, orthogonalizes them by Gram-Schmidt, and removes from each new gradient its projection on every stored vector. It was shown on a 3-layer MNIST network with 200 stored gradients per task and is sensitive to large learning rates.

**O-LoRA** (https://arxiv.org/abs/2310.14152) learns each task in its own LoRA subspace and adds the penalty `lambda * sum_i ||A_i^T A_t||^2` so that the new subspace is orthogonal to earlier ones. No old data is needed.

**Applies here?** All of these need only gradients and weights; none needs activations. EWC and L2-SP: one pass of N gradient calls to build `F` (N in the hundreds; Sung et al. found 32 to 1,024 enough for mask selection), then free. A-GEM and PCGrad: one extra gradient per step. The KL anchor needs the gradient of a whole distribution, which the tools do not return directly, but (derivation) `grad KL(p_old || p_new) = -E_{v ~ p_old} grad log p_new(v)`, so sampling tokens from the original model and raising their log-probability under the edited model is an unbiased estimate. That is replay on text the original model wrote. OGD stores one 40 MB vector per example at 10M float32 weights, so restrict it to the coda. Routing: every guarantee here is first-order and fails when a router flips. Two fixes are available: restrict the edit to coda weights, or use the routing readout as an acceptance test and halve the step until no probe input changes experts.

## C. Low-dimensional and sparse updates

**LoRA** (https://arxiv.org/abs/2106.09685) freezes `W0` and trains a low-rank addition, with `A` Gaussian and `B` zero at the start:

```text
h = W0 x + (alpha/r) B A x
```

With the full-matrix gradient `G = dL/dW` (derivation): `dL/dB = (alpha/r) G A^T` and `dL/dA = (alpha/r) B^T G`. LoRA therefore needs no hooks. LoRA learns the target less well than full fine-tuning but forgets less of the source domain, and full fine-tuning's updates have 10 to 100 times higher rank (https://arxiv.org/abs/2405.09673). DoRA splits each matrix into magnitude and direction and applies LoRA to the direction (https://arxiv.org/abs/2402.09353).

**(IA)^3** (https://arxiv.org/abs/2205.05638) learns vectors that rescale activations. Rescaling a layer's output is rescaling the rows of its matrix, `W' = diag(l) W`, so (derivation) `dL/dl_i = sum_j G_ij W_ij`: row sums of the gradient-times-weight table already computed here.

**BitFit** (https://arxiv.org/abs/2106.10199) trains only bias terms. This model has none. The closest analogs are RMSNorm gains, if they are learned, or an added logit bias (family F).

**Diff pruning** (https://arxiv.org/abs/2012.07463) learns a sparse difference vector under a relaxed L0 penalty and matches full fine-tuning on GLUE while changing 0.5% of weights.

**Lottery-ticket sparse fine-tuning** (https://arxiv.org/abs/2110.07560):

1. Fine-tune all weights.
2. Keep the K weights with the largest `|theta1 - theta0|` as a mask.
3. Reset to `theta0` and fine-tune again with the gradient multiplied by the mask.
4. The result is a sparse difference that can be added to other such differences.

The authors report that sparsity reduces interference between composed fine-tunings. The method adapts the lottery ticket hypothesis (https://arxiv.org/abs/1803.03635).

**Fisher mask** (https://arxiv.org/abs/2111.09839): compute the empirical Fisher above on the task data (1,024 samples in most experiments), keep the top k weights (0.5% in the main setting), and train only those.

**Which weights minimize side effects?** There is no settled rule. The verified evidence: first or last block beats all blocks (Zhu et al.); low-rank updates forget less; sparse updates compose with less interference; and in mixture-of-experts models, tuning only the experts a task routes to matches full fine-tuning (https://arxiv.org/abs/2407.01906). None of these papers selects weights by *low importance to other behavior*; a mask scored by target Fisher divided by retain Fisher is the natural experiment and is this document's suggestion.

**Applies here?** All implementable now. LoRA and (IA)^3 cost the same gradient call as a plain edit. A Fisher mask costs one Fisher pass per data set. Routing: apply each method to coda matrices first. For the core, the expert-selection result suggests editing only experts that the target examples use and held-out text rarely uses, which the routing readout can find; but shared loop weights mean any core edit can still flip later routing.

## D. Task arithmetic

A task vector is `tau = theta_finetuned - theta_pretrained` (https://arxiv.org/abs/2212.04089).

1. Fine-tune from the starting model on the behavior and subtract to get `tau`.
2. Combine: negation `-tau` removes the behavior; a sum adds several; `tau_C + (tau_B - tau_A)` transfers by analogy.
3. Apply `theta_new = theta + lambda * tau`, choosing `lambda` on held-out data (for text, the largest value keeping perplexity within 0.5 of the original).

All vectors must come from the same starting weights. Negating a toxicity vector cut toxic generations from 4.8% to 0.8% on GPT-2 Large but only from 3.7% to 2.5% on GPT-2 Small; the paper says the method works better on larger models. A gradient-ascent baseline reached 0% toxicity and destroyed perplexity. TIES (https://arxiv.org/abs/2306.01708) merges several vectors by zeroing small entries, choosing one sign per weight, and averaging only entries that agree with it (exact thresholds not verified). The property that makes arithmetic work, weight disentanglement, arises in pre-training and was absent when fine-tuning from random initialization; larger models have more of it (https://arxiv.org/abs/2305.12827).

**Applies here?** Implementable now and nearly free: subtract two checkpoints, sweep `lambda`. Expect a weaker effect than published. Routing: a full-model task vector moves routers and embeddings, so count routing flips along the `lambda` sweep, and also test a vector restricted to coda weights.

## E. Activation-level steering

**ActAdd** (https://arxiv.org/abs/2308.10248): run two contrasting prompts ("Love", "Hate"), record the residual stream at layer `l`, and add `c` times the difference to the residual stream of the user's prompt at the first positions. It uses forward passes only, with `c` between 3 and 20 and middle layers working best, on GPT-2 XL and larger.

**Contrastive activation addition** (https://arxiv.org/abs/2312.06681) averages over many pairs and adds the result at every position after the prompt:

```text
v = (1/|D|) sum over (p, c_pos, c_neg) of [ a_L(p, c_pos) - a_L(p, c_neg) ]
```

It used 290 to 1,000 multiple-choice pairs per behavior on Llama 2 chat models and checked side effects on MMLU.

**Representation engineering** (https://arxiv.org/abs/2310.01405) takes the first principal component of activation differences as a "reading vector", then adds it, subtracts it, or projects it out: `R' = R - (R.v/||v||^2) v`.

**Sparse-autoencoder steering** trains an autoencoder on activations to obtain sparse features and then raises one feature; turning up a single feature made Claude 3 Sonnet fixate on the Golden Gate Bridge (https://www.anthropic.com/news/golden-gate-claude). On the AxBench benchmark, SAE steering lost to prompting, fine-tuning, and plain difference-of-means (https://arxiv.org/abs/2501.17148).

**Applies here?** Not yet. Every method in this family reads and writes the residual stream mid-network, which this project cannot do. The existing contrast pairs are already the right data for CAA. Once hooks exist the cost is two forward passes per pair. Routing: a vector added before a router changes routing, so the first experiments should add it at the coda input. A fixed added vector in a bias-free model cannot be folded into the existing weights.

## F. Decoding-time control

All of these need only logits and run two or three forward passes per token.

**Classifier-free guidance** (https://arxiv.org/abs/2306.17806), with condition `c` and an optional negative prompt in place of the unconditional term:

```text
log P'(w | ctx, c) = log P(w | ctx) + gamma * ( log P(w | ctx, c) - log P(w | ctx) )
```

`gamma = 1.5` was used on benchmarks; higher values hurt accuracy. The smallest models tested were GPT-2 small and Pythia-160M.

**Contrastive decoding** (https://arxiv.org/abs/2210.15097), with a strong "expert" and a weak "amateur":

```text
score(x) = log p_exp(x) - log p_ama(x)    if p_exp(x) >= alpha * max_w p_exp(w),   else -infinity      (alpha = 0.1)
```

**DExperts** (https://arxiv.org/abs/2105.03023), with base logits `z`, expert `z+`, anti-expert `z-`:

```text
P'(x) = softmax( z + alpha * (z+ - z-) )
anti-expert only:   softmax( (1 + alpha) z - alpha z- )
```

`alpha` was 2.0 for toxicity. Base logits are truncated to top-k or top-p first so the experts cannot revive tail tokens. Side effects are measured by perplexity under a larger model and distinct n-gram counts.

**PPLM** (https://arxiv.org/abs/1912.02164) takes gradient steps on the cached activations to raise an attribute model's score, then samples from `p_modified^g * p_original^(1-g)`, with `g` from 0.8 to 0.95. It needs activations and gradients with respect to them.

**Logit bias** adds a fixed vector `b` to the logits. It can be trained from forward passes alone (derivation): `d log p(y) / d b = onehot(y) - softmax(z + b)`.

**Applies here?** CFG, contrastive decoding, DExperts and logit bias are implementable now; PPLM needs hooks. CFG needs a model that responds to a conditioning prompt, so try it on the fine-tuned chat model. DExperts fits best: use the base model as `z`, a gradient-edited copy as `z+` or `z-`, and vary `alpha`. Routing: each model routes with its own unchanged weights, so the output is smooth in `alpha`, unlike scaling a weight edit. For contrastive decoding the same weights run with one loop iteration could serve as the amateur (this document's suggestion). Gumbel-max sampling with shared noise applies to any combined logit vector.

## G. Unlearning

**Gradient ascent** maximizes the loss on the forget set (https://arxiv.org/abs/2210.01504). On GPT-Neo it damaged the 125M model severely and the 2.7B model little.

**Gradient difference** (TOFU, https://arxiv.org/abs/2401.06121) adds a retain term; a variant swaps it for a KL anchor to the original model on retain data:

```text
L = -L(forget) + L(retain)
```

**NPO** (https://arxiv.org/abs/2404.05868) bounds the ascent:

```text
L_NPO = (2/beta) E_forget[ log( 1 + (pi_theta(y|x) / pi_ref(y|x))^beta ) ]
```

It reduces to gradient ascent as `beta -> 0`, and in the authors' analysis diverges logarithmically where gradient ascent diverges linearly. (Derivation) its gradient is gradient ascent with each example weighted by `2 r^beta / (1 + r^beta)`, `r = pi_theta/pi_ref`, so examples already forgotten stop contributing.

**RMU** (https://arxiv.org/abs/2403.03218) updates three layers to scramble activations on forget text while pinning them on retain text:

```text
L = mean_t || h_new(t) - c*u ||^2  (forget text)  +  alpha * mean_t || h_new(t) - h_old(t) ||^2  (retain text)
```

`u` is a fixed random unit vector.

**Criticisms.** On TOFU none of the baselines forgot effectively, and large forget sets produced gibberish. Fine-tuning on loosely related benign text restores forgotten content (https://arxiv.org/abs/2406.13356). Ten unrelated examples undo most of RMU (https://arxiv.org/abs/2409.18025). MUSE finds that most methods damage utility and cannot handle sequential requests (https://arxiv.org/abs/2407.06460).

**Small models.** A 28M TinyStories transformer was used to compare RMU, data filtering and gradient routing, scoring robustness as the lowest forget loss reached while retraining on 64 forget samples (https://arxiv.org/abs/2410.04332).

**Applies here?** Gradient ascent, gradient difference and NPO are implementable now at one or two gradient calls per step; NPO also needs stored reference log-probabilities. RMU needs hooks. Expect worse collateral damage than published, given the 125M result. Routing: as in B; restrict to the coda or reject steps that flip routing. Add the 64-sample relearning test.

## H. Preference tuning

**DPO** (https://arxiv.org/abs/2305.18290), for preferred `y_w` and dispreferred `y_l`:

```text
L_DPO = -E[ log sigmoid( beta*log(pi(y_w|x)/pi_ref(y_w|x)) - beta*log(pi(y_l|x)/pi_ref(y_l|x)) ) ]
```

Its smallest model was GPT-2 Large.

**Likelihood displacement** (https://arxiv.org/abs/2410.08847): while the loss falls, the log-probability of the preferred response falls too, and probability moves to a third response, sometimes one with the opposite meaning. Training to prefer "No" over "Never" raised "Yes". It happens when the two responses have similar hidden embeddings. The analysis covers any loss that is a function of `ln pi(y+|x) - ln pi(y-|x)`, which includes this project's contrast-pair margin. The fix was to drop training pairs scored as too similar. An earlier paper shows the same failure for pairs with small edit distance and proposes a modified loss, DPO-Positive (https://arxiv.org/abs/2402.13228; loss not verified).

**Small models.** On a GPT-2-scale decoder, DPO added little over supervised fine-tuning, and full fine-tuning beat LoRA (https://arxiv.org/abs/2603.20100).

**Applies here?** Implementable now and already tried. The useful lesson is diagnostic: log `log p(correct)` and `log p(incorrect)` separately for every margin-based edit, and treat a rising margin with a falling `log p(correct)` as displacement. If DPO is retried, combine it with B (projection or KL anchor) and coda-only weights.

## I. What a careful study should report

1. **Target efficacy** on the examples used: success rate and mean margin (ROME, CounterFact).
2. **Generalization** to held-out examples of the same behavior (ROME paraphrase score; MEND edit success over an equivalence neighborhood).
3. **Specificity** on near but different inputs (ROME neighborhood score), and consistency of related behavior (RippleEdits).
4. **General capability**: held-out loss or perplexity (MEND drawdown; perplexity as a surrogate, https://arxiv.org/abs/2402.09656) and a few unrelated tasks (https://arxiv.org/abs/2401.04700).
5. **Distribution shift** from the original model: KL on reference text (MEND's locality loss; ActAdd reports per-token log-probability shifts). No benchmark opened reports total variation.
6. **Robustness of the change**: does brief further training undo it (the 64-sample test; https://arxiv.org/abs/2406.13356)?
7. **Scale and sequence**: repeat after 1, 10, 100 edits (https://arxiv.org/abs/2401.07453; MUSE).
8. **One combined score** only as a harmonic mean, so that a zero anywhere shows (ROME; TOFU's model utility).

For this model add two: routing flips on a fixed probe set, and sample comparisons under shared Gumbel noise.

## Could not verify

- ROME: the number of samples used to estimate `C`.
- RMU: the values of `c` and `alpha`.
- TIES trim fraction and sign rule; which activations (IA)^3 rescales; the lottery-ticket pruning procedure; MEND's full model list. Abstracts only.
- The exact similarity score used to filter pairs in the likelihood-displacement paper, and the exact DPO-Positive loss.
- SAE steering mechanics: the "Scaling Monosemanticity" and "Towards Monosemanticity" pages were too large to open. Only the Golden Gate Claude announcement was read.
- The metric names reliability / generalization / locality / portability in the editing surveys (https://arxiv.org/abs/2305.13172, https://arxiv.org/abs/2401.01286).
- Any result for ROME-family editing, activation steering, task arithmetic or DPO near 10M parameters: none found in a limited search, which is not proof that none exists.
- Wall-clock cost on a laptop CPU: not measured. Costs above are counts of gradient calls and forward passes.
- Every line marked "(derivation)": the LoRA and (IA)^3 gradients, the sampled KL anchor, the NPO example weight, the logit-bias gradient, and the rank-one recovery of coda keys.
- OGD's orthogonalization formula differs between the paper's text and its algorithm box; the ground-truth-logit version is summarized here.
- The classifier-free guidance formula has an index typo in the source's HTML; the corrected form is given.
