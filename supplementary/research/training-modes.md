# Training modes that do not need a clean gradient

*Written 2026-11-28. "Abstract only" means I read the arXiv abstract, not the paper. Laptop costs are my estimates, not measurements.*

## Summary

1. Attack the routing problem at its source: make the gate continuous, so a routing change no longer makes the output jump. ReMoE does this with a ReLU gate, and its authors report it beats top-k on language models.
2. Standard mixture-of-experts training ignores the top-k problem: the router only gets a gradient through the gate values of the experts it picked.
3. Two cheap fixes give the router a signal about experts it did not pick: Default MoE and SparseMixer.
4. Evolution strategies (ES) optimize a noise-smoothed objective, so they tolerate hard routing, at the price of large populations.
5. EGGROLL's own from-scratch language model needed a population of 2^20 and about 180 times the GPU-hours of its backprop baseline.
6. ES fine-tuning of pretrained models works with small populations (30 to 8,192) on narrow reward tasks.
7. EGGROLL uses mirrored pairs, rank 1 everywhere in its language experiments, and simple shaping (sign of the pair difference, or a z-score).
8. Forward gradients are exact derivatives, so they are as blind to routing flips as backprop. Not useful here.
9. Forward-Forward has no language-model evidence. Not useful here.
10. Nothing I read shows any of these methods making extra loops useful. ES only makes the test affordable.

## Ranked shortlist

1. **Continuous gate (ReMoE-style ReLU routing, or dense-to-sparse training).** Removes the discontinuity itself and keeps backprop; only a dense warm-up costs extra.
2. **Dense router gradient at sparse cost (Default MoE).** A small change; tells the router about the 30 experts it did not pick.
3. **ES on the 16,384 router weights only, backprop for the rest.** The one place where a small population is plausible, because the search space is small.
4. **Noise on the router scores during training (noisy top-k).** Free; smooths the expected loss and trains the model to survive flips.
5. **ES fine-tune over the full loop (16+ passes, no truncation).** The only affordable direct test of whether deep loops can be made to help.

## Comparison

| Method | Backward pass | Forward passes per step | Handles hard routing | Evidence on LMs |
| --- | --- | --- | --- | --- |
| Backprop, plain top-k (current) | yes | 1 | no | strong |
| ES / EGGROLL | no | population N (30 to 2^20 in the sources) | yes | some (fine-tuning strong, pretraining weak) |
| PES / NRES | no | N per truncation window | yes | none beyond a toy LSTM |
| MeZO / SPSA | no | 2 | partly | strong for fine-tuning, none for pretraining |
| Forward gradient | no (forward-mode AD) | 1 | no | some (fine-tuning baseline only) |
| Forward-Forward | no | 2 | no | none |
| Straight-through / Default MoE / SparseMixer | yes | 1 | partly (fixes the gradient, not the jump) | some |
| ReLU gate / dense-to-sparse | yes | 1 (dense phase costs more) | yes | some |
| Noisy or Gumbel top-k | yes | 1 | partly | some |
| REINFORCE router | yes (rest of model) | 1 | yes | some, fragile |
| Backprop + ES on routers | yes + no | 1 + N | yes | none |

## A. EGGROLL

### A1. What the paper and code state

Paper: <https://arxiv.org/html/2511.16652>. Code: <https://github.com/ESHyperscale/HyperscaleES>, <https://github.com/ESHyperscale/nano-egg>.

Update rule (paper Section 4.1, Algorithm 1, Eq. 18):

```text
E_i = (1/sqrt(r)) * A_i * B_i^T        entries of A_i, B_i i.i.d., zero mean, unit variance
f_i = fitness(M + sigma * E_i)
M  <- M + (alpha / N) * sum_i E_i * f_i        (1/sigma is absorbed into alpha)
```

What the library actually does (`src/hyperscalees/noiser/eggroll.py`):

```text
members 2j and 2j+1 share (A, B); one uses +sigma, the other -sigma     (mirrored pairs)
z_i = (f_i - mean(f)) / sqrt(var(f) + 1e-5)       (group mean per prompt, global variance)
g   = sqrt(N) * (1/N) * sum_i z_i * (+-sigma / sqrt(r)) * A_i * B_i^T
M  <- optimizer(g)                                 (default optax.sgd, lr = lr_scale)
```

The code multiplies the step by sigma and sqrt(N); it does not divide by sigma.

| Experiment | Population | Sigma | Learning rate | Rank | Fitness shaping | Where |
| --- | --- | --- | --- | --- | --- | --- |
| EGG pretraining (int8, character-level) | 2 to 2^20; 16 sequences, 100 tokens per update | 2^-4 | alpha = 1/(0.015t+1), the fraction of weights moved one int8 step; no momentum | 1 | sign(s+ - s-) per mirrored pair | Section 6.1, Appendix H, I |
| Countdown, RWKV-7 1.5B | 256 | 7e-4 | scale 0.125, plain gradient descent | 1 | per-question z-score, global variance (Eq. 31) | Table 10 |
| GSM8K, RWKV-7 7B | 8,192 (512 per prompt, 16 prompts) | 2e-3 | scale 0.06 | 1 | same | Table 12 |
| int8 distillation, RWKV-7 7B | 8,192 | 0.4 | 3e-7, Adam, then thresholded to +-1 steps | 1 | mirrored pairs, score-weighted | Table 14, Appendix K |
| Qwen3 reward fine-tuning | 2,048 (4B), 256 (1.7B) | 0.001 | 0.001 | 1, noise reused 4 steps | not stated | Appendix L, Table 3 |
| RL from scratch (3x256 MLP) | 512 to 4,096 (searched) | 0.05 to 0.5 | 1e-3 to 1e-1; SGD, Adam or AdamW | 1, 2 or 4 | rank transform on or off | Table 15 |

Other stated facts:

- Mirrored sampling: yes, in pretraining (Appendix H.2), in quantised fine-tuning (Appendix K.2) and in the code. Algorithm 1 in the main text does not show it.
- Population 2, "analogous to MeZO", "significantly underperforms" for pretraining (Section 6.1).
- Population 2^20 needed "around 180 times more GPU-hours than the backprop baseline" (Section 6.1).
- In the GSM8K run only weight matrices were perturbed ("Freeze non-LoRA params: True", Table 12).
- The EGG model is about 5M parameters by my count from the nano-egg code (6 layers, width 256). The paper does not state it.

**Applies here?** The recipe is now complete enough to copy: rank 1, mirrored pairs, sign-of-difference shaping, fixed sigma. The paper's own evidence argues against ES pretraining on one laptop: a 5M model needed a million members. The batched low-rank trick matters less at 10M parameters, where a 40 MB weight copy per member is cheap next to scoring it; its use here would be one member per sequence. Training runs near 12,000 tokens/s (`docs/pretrain.md`); if forward-only is 2-3x faster (assumed), 4,096 members of 100 tokens each take about 15 s per step. Success: fine-tuning on a narrow scored task beats the same wall-clock of backprop on held-out score. Unlikely: matching backprop on general next-token loss.

### A2. ES fine-tuning of LLMs (Qiu et al., arXiv 2509.24372)

<https://arxiv.org/html/2509.24372>. Full-size Gaussian noise on every parameter, regenerated from seeds and applied in place layer by layer.

```text
theta <- theta + alpha * (1/N) * sum_n Z_n * eps_n       Z = z-scored rewards
```

N = 30, sigma = 0.001, alpha = 5e-4 for every Countdown run; greedy decoding. No mirrored sampling, rank transform, weight decay or Adam, by choice (Section 3.2). Ablation over N = 16, 30, 64, 128: larger was better, "differences were modest" (Appendix A.2). Models: Qwen2.5 0.5B-7B, Llama3 1B-8B.

**Applies here?** The existing CPU prototype already resembles this. It shows small populations suffice on a pretrained model with a narrow reward. Their models are 50 to 800 times larger than ours; whether N = 30 works at 10M is untested. Success: fixing agreement errors without raising held-out loss.

## B. Training without a gradient

### B1. Classic ES (Salimans et al. 2017)

<https://arxiv.org/abs/1703.03864>

```text
theta <- theta + alpha * (1 / (n * sigma)) * sum_i F_i * eps_i,   eps_i ~ N(0, I)
```

They always evaluate pairs (eps, -eps), replace returns by their ranks ("fitness shaping"), apply weight decay, and keep sigma fixed (Section 2.1). Natural ES is the framework this simplifies (<https://arxiv.org/abs/1106.4487>, abstract only). Cost: N forward passes, no backward pass, inference memory.

**Applies here?** Covered by A. Rank shaping is worth adding to the prototype when scores have outliers; a routing flip produces exactly such outliers.

### B2. Persistent ES and Noise-Reuse ES

PES splits a long unrolled computation into truncated windows, does an ES update after each, and removes truncation bias by accumulating correction terms across windows (<https://arxiv.org/html/2112.13835>). NRES reuses one noise sample for the whole unroll and has provably lower variance (<https://arxiv.org/html/2304.12180>). Evidence: learned optimizers, dynamical systems, RL; the only language test is a 5-unit LSTM in a variance plot.

```text
PES, per window:  xi_i <- xi_i + eps_i;   g = (1 / (N * sigma^2)) * sum_i xi_i * L_window(theta + eps_i)
```

Cost: N partial unrolls per update, inference memory; each member keeps its own running state.

**Applies here?** Not needed. These exist for unrolls of thousands of steps. Our loop is at most 16 passes, so plain ES over the whole loop is already unbiased and fits in memory. What carries over is the motivation: ES has no truncation bias; backprop through the last 4 passes does. For shortlist item 5, success is held-out loss at 16 passes falling below the loss at 1 pass, which backprop has not achieved here.

### B3. MeZO and SPSA

<https://arxiv.org/html/2305.17333>. SPSA needs two loss measurements whatever the dimension (<https://www.jhuapl.edu/spsa/>).

```text
g = [ L(theta + eps*z) - L(theta - eps*z) ] / (2*eps) * z,   z ~ N(0, I);   theta <- theta - eta * g
```

Two forward passes, inference memory (noise is regenerated from a seed). Works for fine-tuning up to 66B parameters, but a "simple prompt is crucial", and the theory relies on pretraining giving a low effective rank. Follow-ups: a benchmark (<https://arxiv.org/html/2402.11592>), Sparse MeZO (<https://arxiv.org/abs/2402.15751>) and low-rank LOZO (<https://arxiv.org/abs/2410.07698>), the last two abstract only.

**Applies here?** MeZO is the prototype with one pair instead of 32, and EGGROLL reports population 2 fails for pretraining. With finite eps it does see routing flips, but one pair is a very noisy view. Use only as the cheapest baseline.

### B4. Forward gradients

<https://arxiv.org/html/2202.08587>

```text
g = (grad f(theta) . v) * v,   v ~ N(0, I)       (directional derivative from forward-mode AD)
```

One forward pass, no stored activations. Variance grows with parameter count; local losses and activation perturbation were needed to match backprop on MNIST and CIFAR-10, and ImageNet was not matched (<https://arxiv.org/html/2210.03310>). A separate analysis argues high dimensions are hard (<https://arxiv.org/abs/2209.06302>, abstract only).

**Applies here?** No. It is an exact derivative of the same discontinuous function, so it mispredicts flips exactly as backprop does. It would remove the 4-pass memory limit, but one random direction in 10M dimensions is far noisier than a truncated gradient.

### B5. Forward-Forward

<https://arxiv.org/html/2212.13345>. Each layer is trained locally to score real data high and negative data low. 1.36% test error on MNIST; the author says it is "somewhat slower than backpropagation and does not generalize quite as well". He could not replicate one of his own next-character results.

**Applies here?** No. No language evidence, and local losses do nothing for routing or loops.

## C. Gradients through a hard choice

### C1. What mixture-of-experts papers actually do

- **Shazeer et al. 2017** (<https://arxiv.org/html/1701.06538>): add learned Gaussian noise to router scores, keep the top k, softmax over those. They admit "theoretically scary discontinuities", report no problem in practice, and train by plain backprop through the kept gate values.

```text
H(x)_i = (x . W_g)_i + StandardNormal() * Softplus((x . W_noise)_i)
G(x)   = Softmax(KeepTopK(H(x), k))
```

- **Switch Transformer** (<https://arxiv.org/html/2101.03961>): top-1; "the gate value ... permits differentiability of the router"; plus the load-balancing loss we already use.
- **ST-MoE** (<https://arxiv.org/html/2202.08906>): adds a stability penalty on router logits. It does not address top-k.

```text
L_z = (1/B) * sum_i ( log sum_j exp(x_ij) )^2
```

- Fixed hash routing was reported competitive with Switch-style learned routing (<https://arxiv.org/abs/2106.04426>, abstract only). A later large comparison found a balanced learned router "consistently outperforms" hashing (<https://arxiv.org/html/2202.01169>). So learning the router helps, but a model also works when the router learns nothing.

**Applies here?** This is our current setup; it explains the measurement rather than fixing it. Add the z-loss only if router logits are growing.

### C2. Straight-through, SparseMixer, Default MoE

Straight-through: use the hard choice forward, differentiate as if it were soft (<https://arxiv.org/abs/1308.3432>, abstract only). For experts this needs every expert's output, which removes the saving (<https://arxiv.org/html/2310.00811>). SparseMixer approximates the missing terms with a mid-point rule and reports up to 2x faster convergence on Switch Transformer. Default MoE fills in unpicked experts with a running average of their past outputs (<https://arxiv.org/html/2504.12463>):

```text
router gradient uses  E_i(x)        for picked experts
                      EMA of E_i     for the others
```

Tested on 2B-parameter models.

**Applies here?** Yes, cheap: one average vector per expert (2 x 32 x 256 numbers). It corrects what the router learns but leaves the output jump at a flip, so the 100-300x prediction error would remain. Success: lower held-out loss at equal tokens and more even expert use. Risk: untested below 2B parameters.

### C3. Continuous gates and dense-to-sparse training

ReMoE replaces softmax-plus-top-k with a ReLU gate and an adaptive L1 penalty that holds the average number of active experts at k (<https://arxiv.org/html/2412.14711>). A gate falls to zero smoothly as an expert switches off, so there is no jump. Training naturally passes through a dense stage, a sparsifying stage and a sparse stage. It beat top-k for 182M-978M active parameters and 4-128 experts. Related: train dense, infer sparse (<https://arxiv.org/html/2404.05567>); a gate annealed from dense to sparse (<https://arxiv.org/abs/2112.14397>), a smooth select-k gate (<https://arxiv.org/abs/2106.03760>) and soft merging of expert weights (<https://arxiv.org/abs/2405.03133>), all three abstract only.

A minimal variant, my own suggestion in the spirit of sparsemax (<https://arxiv.org/abs/1602.02068>, abstract only), not from a paper:

```text
g_i = relu(h_i - h_(3))     h_(3) = third-largest score;   weights = g / sum(g)
```

Exactly two experts stay active, and the second one's weight reaches zero at the moment it would be swapped.

**Applies here?** The most direct answer to problem 1. A dense warm-up costs about 16x the expert compute (32 experts instead of 2); the thresholded variant costs nothing. Success: in a rerun weight study, gradient predictions hold when the active set changes, and held-out loss is no worse. Risks: with ReLU routing the active count varies per token, and nothing was tested near 10M parameters.

### C4. Gumbel-softmax, Gumbel top-k, relaxed top-k

Add Gumbel noise to the scores and use a softmax whose temperature is annealed toward a hard choice (<https://arxiv.org/abs/1611.01144>, <https://arxiv.org/abs/1611.00712>). Taking the top k of Gumbel-perturbed scores samples k items without replacement (<https://arxiv.org/abs/1903.06059>); a relaxed version exists (<https://arxiv.org/abs/1901.10517>). All four abstract only.

```text
y = softmax( (log pi + Gumbel noise) / tau ),   tau annealed toward 0
```

**Applies here?** The soft version needs all 32 experts (16x expert cost). The cheap part is the noise alone, as in Shazeer: pick the top 2 from noisy scores in training. The expected loss becomes smooth in the router weights, and experts near a boundary are pushed to be interchangeable. Success: flips caused by a 1% weight change cost less loss. No single forward pass becomes continuous.

### C5. REINFORCE for the router

Treat the choice as an action and the negative loss as reward (<https://arxiv.org/abs/1511.06297>, abstract only).

```text
grad_router = (reward - baseline) * grad log p(chosen experts)
```

No extra passes. In the large routing comparison it was "less robust and scalable" and the most hyperparameter-sensitive of three methods (<https://arxiv.org/html/2202.01169>).

**Applies here?** Low priority. One reward per token must be shared across up to 2 x 16 routing choices, each affecting later tokens. Variance-reduced versions exist (<https://arxiv.org/abs/1703.07370>, <https://arxiv.org/abs/1711.00123>, abstracts only) but need a relaxed model too.

## D. Hybrids

Precedents:

- Learned-optimizer training combined a backprop gradient with an ES gradient by inverse-variance weighting, because the backprop one's variance went from far lower to far higher than the ES one's during training (<https://arxiv.org/html/1810.10180>).
- Guided ES stretches the ES search distribution along an available but untrustworthy gradient (<https://arxiv.org/abs/1806.10230>, abstract only).
- Zeroth-order for shallow layers plus backprop for deep layers, for LLM fine-tuning (<https://arxiv.org/html/2402.11592>, Section on hybrid ZO-FO).
- Evolution plus policy gradients in RL (<https://arxiv.org/abs/1805.07917>, abstract only).

I found no paper that trains experts by backprop and the router by ES.

**Applies here?** Shortlist item 3. Backprop updates everything; every K steps, ES adjusts the 16,384 router weights on the true loss with real routing, guided by the router's backprop gradient. Estimated cost: 128 mirrored pairs of 2,048 tokens each, about 17 s per ES step. Success: a held-out gain larger than the same seconds of extra backprop give. Be skeptical: hash routing being competitive suggests the ceiling on router gains is low; and ES at 16 passes costs roughly 4x as much, with no evidence yet that depth has anything to give.

## Could not verify

- Which population size first matches the backprop baseline in EGGROLL's pretraining plot (figure only).
- EGG's parameter count (my estimate from code).
- EGGROLL inconsistencies: Figure 4 says 1,024 generations per GPU, Table 10 says 1,536; Appendix N.3 text says "8096 v.s. 512", the tables say 8,192 and 256.
- Fitness shaping and mirrored sampling in the Qwen and RL experiments; which rank won per RL environment.
- Forward-only throughput of this model; every laptop cost above.
- MeZO's step count relative to backprop fine-tuning.
- All sources marked "abstract only".
- Any result for these methods on a model near 10M parameters, on a looped model, or with per-pass re-routing. I found none.
- The thresholded gate in C3 is untested anywhere I know of.
