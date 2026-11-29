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

Source: the project page and the arXiv abstract (*Evolution Strategies at the Hyperscale*, Sarkar, Fellows, Duque and others, arXiv 2511.16652, November 2025). A later research pass read the paper's appendices and code; its findings are in [The recipe, from the paper and code](#the-recipe-from-the-paper-and-code) below and in full in [supplementary/research/training-modes.md](../supplementary/research/training-modes.md).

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

The page calls the work "an early research checkpoint".

### The recipe, from the paper and code

The project page leaves out the settings. These come from the paper's appendices and its public code, as read by a research pass on 2026-11-28 ([full notes with section references](../supplementary/research/training-modes.md#a-eggroll)):

```text
E_i = A_i · B_iᵀ / sqrt(r)             A, B: independent, zero mean, unit variance
f_i = score of the model with weights  M + σ·E_i
M  ←  M + (α / N) · Σ_i  E_i · f_i
```

| Setting | What the paper and code do |
| --- | --- |
| Rank | 1 in every language experiment |
| Mirrored pairs | Yes: two members share a perturbation, one added and one subtracted |
| Turning scores into weights | The sign of each pair's score difference (pretraining), or a z-score (fine-tuning) |
| Noise size σ | 2⁻⁴ for integer pretraining; 7e-4 to 2e-3 for fine-tuning billion-parameter models |
| Population | 2 up to 2²⁰ for pretraining; 256 to 8,192 for fine-tuning |

Two findings from the paper that matter for planning:

- **A population of 2 "significantly underperforms"** for pretraining.
- **The million-member pretraining run cost about 180 times the GPU-hours of its backpropagation baseline.** Gradient-free pretraining works, at a very high price.

A related paper fine-tuned language models with plain full-rank ES using a population of only 30 (Qiu et al., arXiv 2509.24372). So small populations can be enough for fine-tuning a pretrained model on a narrow goal, at least for models 50 to 800 times larger than this one.

## Why this matters for LoopMind specifically

Four things measured in this project line up with what ES offers.

**1. LoopMind has a hard decision that gradients cannot see.** Each core layer's router picks 2 experts out of 32 by a hard top-2 choice. The [weight study](weight-study.md) measured the consequence: when an edit leaves the routing alone, a gradient predicts its effect almost exactly; when a routing decision flips, the prediction is off by 100 to 300 times as much. In the looped model, a 1% change to almost any part reroutes every test item. ES does not care: it scores the model as it actually runs, routing included.

**2. LoopMind can only learn from its last 4 loop passes.** Backpropagation has to store every pass it learns through, so memory limits training to the last 4 ([architecture.md, Decision 12](architecture.md#decision-12-learn-from-only-the-last-four-passes)), and affordable training averages 4 loops where the design it follows used about 32. ES has no backward pass. Memory is the same at 4 loops or 64, and every pass is "learned through" equally. Of the four points, this is the one that could change what the architecture is capable of.

**3. These models tolerate very low precision.** The weight study found that 8-bit weights change nothing measurable, and half of each weight's bits are noise. The EGGROLL integer model is trained in 8 bits from the start. Backpropagation needed full 32-bit weights here ([Decision 16](architecture.md#decision-16-full-precision-numbers-f32)); ES does not.

**4. What we care about is not differentiable.** The goal is right answers under random sampling. Backpropagation trains on a stand-in (the probability of the reference text). ES can score sampled answers directly.

## The costs, stated plainly

- **Sample efficiency.** Their language model used a population of a million per step, and about 180 times the GPU-hours of training the same model by backpropagation. A backward pass gives the direction for all 9.9M weights at once; an ES copy gives one number. On one laptop GPU, populations in the thousands are realistic, not millions.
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

**How this compares with the paper's recipe.** Dividing by √rank, rank 1, mirrored pairs, and weighting by normalized score differences all match what the paper and its code do. Two choices are mine: sizing the noise relative to each matrix's typical weight instead of one fixed σ, and stepping by a fixed fraction of the weights' size instead of a learning rate.

**What is not implemented:** the batched forward pass that is EGGROLL's actual contribution. This version builds each copy's weights in full and scores copies one at a time on the CPU, which is fine for a 10M model and a population of 64 and would be hopeless at scale.

**Three scopes** are compared: all weights, only weights after the last router, and **only the routers**. The last is the natural test: 16,384 weights that decide every routing choice, which a gradient can only see through a side channel.

Each round also reports the **cosine** between the ES direction and the gradient direction for the same scope: 1 would mean they agree exactly, 0 that they are unrelated.

### Results

The no-loop 50M model, 32 mirrored pairs (64 scored copies) per round, six rounds, steps of 0.1% of the weights' size. 165 edited items, 155 held out. For comparison, the gradient method on the same items took the edited items from 56.4% to 100% ([weight-study.md, Section 5](weight-study.md#5-editing-the-weights-to-fix-wrong-answers)).

| Weights evolved | Edited items right | Unseen items, same kind | Rise in held-out loss | Total gain in the edited items' margin | Routing decisions changed | Cosine with the gradient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Unedited* | 56.4% | 52.9% | – | – | – | – |
| All weights (9.9M) | 57.0% | 56.1% | 0.000 | +0.07 | 2.9% | 0.001 |
| After the last router (3.9M) | 57.0% | 52.9% | 0.000 | +0.01 | 0.0% | 0.002 |
| Routers only (16,384) | 57.6% | 57.4% | 0.000 | +0.22 | 8.0% | about 0 |

- **With 64 copies per round, evolution does not fix the answers.** No scope moved accuracy beyond noise; with about 160 items, 4 points either way is noise. The gradient method gained about +0.6 in margin per round on the same task; the best evolution scope gained +0.22 over six rounds.
- **The evolved direction is unrelated to the gradient.** A cosine of 0.001 to 0.003 is what a random direction would give in millions of dimensions. Sixty-four numbers per round cannot locate a direction among millions of weights. This is the sample-efficiency cost in practice, and it matches the paper's populations of hundreds to a million.
- **The routers are the one place it moved.** Evolving only the 16,384 router weights gained three times the margin of evolving everything, while changing 0.2% of the weights. The gradient predicted no gain at all from those steps (and for some rounds pointed slightly the other way), yet margin rose in five rounds of six, with 8% of routing decisions changed. That is the pattern expected if the gain comes through routing choices, which the gradient cannot see. It is suggestive, not established: accuracy did not move beyond noise.
- **Nothing was damaged.** Held-out loss did not change for any scope, because the steps were small and mostly in directions that do little.

**A second run on the routers, with twice the population.** 64 mirrored pairs (128 scored copies) per round, scored on four engines in parallel by the [lab crate](../supplementary/lab/README.md):

| Round | Edited items right | Unseen items | Held-out loss | Gain in margin: gradient's prediction → measured |
| ---: | ---: | ---: | ---: | --- |
| 0 | 56.4% | 52.9% | 4.184 | – |
| 1 | 57.6% | 54.8% | 4.184 | −0.000 → +0.073 |
| 2 | 59.4% | 55.5% | 4.183 | +0.004 → +0.077 |
| 3 | 59.4% | 56.1% | 4.183 | +0.001 → +0.035 |
| 4 | 60.0% | 56.8% | 4.183 | +0.001 → −0.011 |
| 5 | 59.4% | 57.4% | 4.184 | −0.001 → +0.027 |
| 6 | 61.2% | 56.8% | 4.184 | −0.001 → +0.058 |

The pattern of the first run repeated with a different population and different random draws: the margin rose in five rounds of six, by +0.26 in total, where the gradient predicted nothing. Accuracy on the edited items rose 4.8 points and on unseen items 3.9, with no change in held-out loss and 0.2% of the weights touched. Each accuracy change alone is at the edge of noise; the same direction twice, on both edited and unseen items, makes a real effect more likely than not. It is still small next to what the gradient does elsewhere in the model.

**What these runs do and do not show.** They show that the naive version works mechanically, that a small population is useless for broad edits, and that evolving the routers improves answers a little through routing choices the gradient cannot see. They do not show that evolution is a practical way to tune this model. The step that would test that is a much larger population, which needs the batched forward pass below.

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
