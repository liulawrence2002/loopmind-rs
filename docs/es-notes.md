# Notes: training without gradients (evolution strategies, EGGROLL)

*Written 2026-11-28. Notes on the strategy described at [eshyperscale.github.io](https://eshyperscale.github.io/), why it matters for LoopMind in particular, and a first small experiment with it here.*

## The idea in plain terms

Every model in this project is trained by **backpropagation**: run the model, measure the error, and work backwards through the arithmetic to find how each weight should change. That requires every step of the model to be smooth, so that "a slightly different weight gives a slightly different output".

**Evolution strategies** (ES) throw the backward step away:

1. Make many copies of the model, each with small random changes to its weights.
2. Score every copy on the task. Only the forward pass is needed.
3. Move the real weights toward the changes that scored well and away from those that scored badly.
4. Repeat.

Nothing is differentiated. The model can contain hard decisions, integer arithmetic, table lookups, or sampling, and the score can be anything that can be computed, including "did it get the answer right".

The price is efficiency. Each copy yields one number, so ES needs a very large number of copies to learn what one backward pass learns.

## What the EGGROLL work adds

Source: the project page and the arXiv abstract (*Evolution Strategies at the Hyperscale*, Sarkar, Fellows, Duque and others, arXiv 2511.16652, November 2025). I have not read the full 76-page paper, so anything not on those two pages is marked as unknown below.

**The problem it solves.** Plain ES gives every copy its own full-size random change to every weight matrix. For a large model, storing and applying those is far slower than ordinary inference, so populations stayed small.

**The trick.** Make each copy's random change **low-rank**. Instead of a full random matrix the size of the weight matrix, draw two random vectors and use their outer product (rank 1), or a few such pairs (rank *r*). Then a copy's layer output is

```text
(W + σ·a·bᵀ) x  =  W x  +  σ·a·(bᵀ x)
```

The first term is the same for every copy, so it is one ordinary batched matrix product. The second is a pair of cheap vector operations per copy. No copy's weight matrix is ever built.

**What they report:**

| Claim | Where stated |
| --- | --- |
| A hundredfold speedup over standard ES for billion-parameter models at large populations, reaching up to 91% of plain batched-inference throughput | abstract |
| The rank-1 path is under 10% slower than inference without the perturbation | project page |
| Rank 1 "continues to be strong" in practice; the low-rank update is consistent with full ES as the parameter dimension grows | page footnote, abstract |
| With a population at least as large as the hidden size, the summed update is full-rank even though each copy's change is rank 1 | page footnote |

**Their experiments:**

- **A language model trained from scratch with no gradients, in pure integers ("EGG").** 8-bit integer weights, integer lookup tables for normalization and softmax, no activation functions, a simplified recurrent design. 6 layers, width 256, character-level. Population 2²⁰ (about a million copies), 10 million tokens per second on one H100 GPU. Reported test loss: 3.40 bits per byte.
- **Fine-tuning existing language models for reasoning** (RWKV-7, 1.5B and 7B parameters) on counting and math-word-problem tasks, reported as beating a gradient-based reinforcement-learning baseline. Exact scores are in figures only.
- **Reinforcement-learning tasks from scratch**, reported as matching standard ES while being faster.

**Not stated on the pages I read:** the noise size, learning rate, how scores are turned into update weights, whether mirrored pairs are used, the populations for the fine-tuning runs, and the exact reasoning scores. The page calls the work "an early research checkpoint".

## Why this matters for LoopMind specifically

Four things measured in this project line up with what ES offers.

**1. LoopMind has a hard decision that gradients cannot see.** Each core layer's router picks 2 experts out of 32 by a hard top-2 choice. The [weight study](weight-study.md) measured the consequence: when an edit leaves the routing alone, a gradient predicts its effect almost exactly; when a routing decision flips, the prediction is off by 100 to 300 times as much. In the looped model, a 1% change to almost any part reroutes every test item. ES does not care: it scores the model as it actually runs, routing included.

**2. LoopMind can only learn from its last 4 loop passes.** Backpropagation has to store every pass it learns through, so memory limits training to the last 4 ([architecture.md, Decision 12](architecture.md#decision-12-learn-from-only-the-last-four-passes)), and affordable training averages 4 loops where the design it follows used about 32. ES has no backward pass. Memory is the same at 4 loops or 64, and every pass is "learned through" equally. Of the four points, this is the one that could change what the architecture is capable of.

**3. These models tolerate very low precision.** The weight study found that 8-bit weights change nothing measurable, and half of each weight's bits are noise. The EGGROLL integer model is trained in 8 bits from the start. Backpropagation needed full 32-bit weights here ([Decision 16](architecture.md#decision-16-full-precision-numbers-f32)); ES does not.

**4. What we care about is not differentiable.** The goal is right answers under random sampling. Backpropagation trains on a stand-in (the probability of the reference text). ES can score sampled answers directly.

## The costs, stated plainly

- **Sample efficiency.** Their language model used a population of a million per step. A backward pass gives the direction for all 9.9M weights at once; an ES copy gives one number. On one laptop GPU, populations in the thousands are realistic, not millions.
- **The reported loss is not strong.** 3.40 bits per byte at character level is a working model, not a competitive one. The page presents it as a demonstration that pure-ES, pure-integer pretraining works at all.
- **No evidence yet at our scale for general language.** Their from-scratch model is character-level and recurrent. Whether ES can match backpropagation for a 10M-parameter transformer on real text is open, and likely not at equal compute.
- **Early work.** Details are missing from the public pages, and the authors label it a checkpoint.

A reasonable reading: ES is not a replacement for how LoopMind is pretrained. It is a candidate for the parts backpropagation handles badly here: routing, deep loops, and tuning on outcomes.

## What was tried here

`loopmind study-tune --es-pairs N` runs the edit experiment from the weight study with ES choosing each round's direction instead of the gradient. Same task (fix wrong answers on grammatical agreement), same items, same measurements, so the two are directly comparable.

**How it works:**

1. For each of `N` pairs, draw a rank-1 random change `a·bᵀ` for every weight matrix in scope, sized at 2% of that matrix's typical weight.
2. Score the model with the change added, and again with it subtracted (a **mirrored pair**), on the 160-odd edited items. The score is the same objective the gradient edits climb.
3. Sum the random changes, each weighted by the difference between its two scores.
4. Step the weights along that sum by a fixed 0.1% of their overall size.

**Choices that are mine, not the paper's**, since the pages do not give them: dividing by √rank so the noise has the same size at any rank; sizing the noise relative to each matrix; mirrored pairs; dividing score differences by their spread; the fixed step size.

**What is not implemented:** the batched forward pass that is EGGROLL's actual contribution. This version builds each copy's weights in full and scores copies one at a time on the CPU, which is fine for a 10M model and a population of 64 and would be hopeless at scale.

**Three scopes** are compared: all weights, only weights after the last router, and **only the routers**. The last is the natural test: 16,384 weights that decide every routing choice, which a gradient can only see through a side channel.

Each round also reports the **cosine** between the ES direction and the gradient direction for the same scope: 1 would mean they agree exactly, 0 that they are unrelated.

### Results

*Pending: the first run (32 mirrored pairs, 6 rounds, the no-loop model) is in progress. This section will be filled in from `runs/study/tune-noloop-es.md`.*

## How to do this properly here

In order, each step only worth doing if the one before shows promise:

1. **Finish the small comparison** above, and repeat it on the looped model, where gradients are least trustworthy.
2. **Build the batched low-rank forward pass on the GPU.** Every linear layer computes `W x` once for the whole batch, plus each copy's `a·(bᵀ x)`. The population becomes the batch dimension. With the expert layers already fused into one wide matrix, this is a contained change to the model code, and it is what would take the population from 64 to thousands.
3. **ES for the routers, backpropagation for the rest.** Train normally, but let ES adjust the 16,384 router weights against the true objective. This targets the one component gradients are blind to, in a space small enough for a modest population.
4. **ES for loop depth.** Fine-tune a trained LoopMind with ES at 16 or 32 loops, where backpropagation cannot reach. This tests directly whether more loops can be made useful, which the [whitepaper](whitepaper.md) currently finds they are not.
5. **Score sampled answers.** Use ES to tune on whether sampled answers are right, with shared-noise sampling so two copies differ only because their weights do ([weight-study.md, Section 4](weight-study.md#4-weight-changes-and-sampled-text)).
6. **Integer weights.** Only if the above work: an 8-bit LoopMind trained or tuned by ES.

## Sources

- Project page: <https://eshyperscale.github.io/>
- Paper: Sarkar, Fellows, Duque, et al., *Evolution Strategies at the Hyperscale*, arXiv 2511.16652 (v1 November 2025, v2 February 2026).
- Code, as linked from the page: <https://github.com/ESHyperscale/HyperscaleES> (JAX library) and <https://github.com/ESHyperscale/nano-egg> (single-file integer language model).
