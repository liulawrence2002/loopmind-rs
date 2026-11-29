# LoopMind's architecture, decision by decision

This is a companion to the [whitepaper draft](whitepaper.md). The whitepaper states what the model is and how it is tested. This document explains *why* each part is the way it is. It assumes no background in machine learning: every term is explained where it first appears, and there is a [glossary](#glossary) at the end.

Each decision below has the same four parts:
- **What it is**, in plain words.
- **Why** it was chosen.
- **What it costs**, or what the alternative would have been.
- **How sure we are**: whether this project measured it, or took it on trust from published work.

That last part matters. Many choices here follow other people's papers and were never tested in this project. The document says which. What it says about those papers was checked against the papers themselves on 2026-11-28; the check, with quotes, is in [the research notes](../supplementary/research/looped-moe-training.md#1-fact-check).

## The idea in one paragraph

A language model reads text as a list of small pieces called *tokens* and predicts the next one. It does this by passing the text through a stack of *layers*, each of which refines the model's internal picture of the text. Normally every layer has its own *parameters* (the numbers the model learns), so a deeper model is a bigger model. LoopMind breaks that link in two ways. First, it **reuses the same two layers several times in a row**, so it can think for more steps without storing more numbers. Second, inside those layers it keeps **32 small specialist sub-networks and uses only 2 of them for each token**, so it can store a lot of knowledge while doing little work per token. The whole model has 9.9 million parameters, which is tiny: common chat models have thousands of times more.

## The whole model at a glance

```mermaid
flowchart TB
    text["Text: 'The capital of France is'"] --> tok["Tokenizer<br/>splits text into token ids<br/>(6,400 possible tokens)"]
    tok --> embed["Embedding table<br/>one vector of 256 numbers per token"]
    embed --> prelude["PRELUDE<br/>1 ordinary layer<br/>(runs once)"]
    prelude --> e(["e: the 'reading' of the input"])
    e --> s(["s: working state, starts as e"])

    subgraph LOOP ["CORE: runs r times with the SAME weights"]
        direction TB
        c1["Core layer 1<br/>attention + 2 of 32 experts"]
        c2["Core layer 2<br/>attention + 2 of 32 experts"]
        add(("add e<br/>back in"))
        c1 --> c2 --> add
    end

    s --> c1
    add -->|"pass 2, 3, ... r<br/>experts are chosen again each pass"| c1
    e -.->|"same e every pass"| add
    add -->|"after the last pass"| coda["CODA<br/>1 ordinary layer<br/>(runs once)"]
    coda --> norm["Final normalization"]
    norm --> head["Output head<br/>(the embedding table, reused)"]
    head --> probs["A score for each of the 6,400 tokens<br/>→ ' Paris'"]
```

Reading the picture top to bottom:
1. The text becomes a list of token ids.
2. Each id is swapped for a vector of 256 numbers, the model's starting representation of that token.
3. The **prelude**, one ordinary layer, turns those vectors into `e`, a first reading of the input.
4. The **core**, two layers, runs `r` times. The number `r` is the *loop count*. After each pass, `e` is added back in.
5. The **coda**, one ordinary layer, turns the final state into a form suited to prediction.
6. The **output head** scores every possible next token.

In formula form, exactly as the code computes it:

```text
e = Prelude(Embed(tokens))
s = e
repeat r times:   s = Core(s) + e
logits = FinalNorm(Coda(s)) × Embeddingᵀ
```

The sections below go through each box.

---

## Part 1: The overall shape

### Decision 1. Loop a shared core instead of stacking distinct layers

**What it is.** The two core layers are run `r` times in a row with the same parameters. With `r = 4`, a token passes through 10 layer applications (1 prelude + 2 × 4 core + 1 coda), but the model only stores 4 layers' worth of parameters.

**Why.** At 10 million parameters, parameters are the scarce resource. A standard model with 10 distinct layers at this width would need about 30 million. Looping buys depth, meaning more steps of processing, without buying parameters. There is a second reason: because the loop count is not baked into the weights, you can **choose it when you use the model**. More loops means more computation per token, which in principle lets the same model think longer on demand. This design follows a 2025 paper on a model called Huginn (Geiping et al.). Their 3.5-billion-parameter looped model answered better the more it looped, up to the average loop count it was trained with (32), with smaller gains reported beyond that.

**What it costs.**
- **Time.** Looping does not make the model faster. A pass through the core costs the same whether or not its weights are shared. LoopMind at `r = 4` does 2.5 times the layer work of the same model run once.
- **Flexibility of the weights.** The same two layers must do a useful job at every depth. Distinct layers could each specialize.

**How sure we are.** This is the central claim the whitepaper tests, so it is not taken on trust. Three comparison models are trained on the same data:
- the same model with the loop turned off (same parameters, less compute);
- a 10-layer model with distinct layers (same compute, three times the parameters);
- LoopMind trained with deeper loops.

First measurement, after 50M tokens of training: the looped model's error on unseen text is 4.200 at 4 loops against 4.321 at 1 loop (lower is better). So looping does help the model that was trained to loop. Whether it beats the no-loop model, which is the fair comparison, is being measured now.

### Decision 2. A prelude and a coda around the loop

**What it is.** One ordinary layer before the loop (the prelude) and one after it (the coda). Neither is repeated.

**Why.** The first and last steps of a language model do different jobs from the middle. The first has to turn raw token vectors into something meaningful in context. The last has to turn an abstract internal state back into a guess about a concrete next token. If those jobs were given to the looped layers, the same weights would have to do three things: read, think, and write. Giving reading and writing their own layers leaves the core free to do only the repeated thinking step. This three-part layout is taken directly from Huginn.

**What it costs.** Two layers' worth of parameters (about 1.6 million, a sixth of the model) that are used once per token rather than `r` times.

**How sure we are.** Taken on trust from the Huginn paper. This project has not tried a model without them.

### Decision 3. Add the input back in on every pass

**What it is.** After each pass through the core, the prelude's output `e` is added to the state: `s = Core(s) + e`. The loop starts from `s = e`.

**Why.** A loop that only ever sees its own previous output can drift: small errors compound, and after many passes the state may have little to do with the original input. Adding `e` back each time keeps the input in view, the way a person re-reads the question while working on it. It is also what makes it reasonable to run *more* passes than the model trained with: each pass is anchored to the same input, so extra passes tend to refine the state rather than wander.

**The alternative.** Huginn itself does this differently: it starts the loop from random noise, uses a small learned layer to combine the state with the input on each pass, and rescales the core's output with a normalization step. LoopMind uses a plain addition, which has **no parameters at all**, starts from `e`, and has no normalization at that point. The Huginn paper notes that addition "works equally well for smaller models", which supports the first simplification. Dropping the normalization is this project's own choice. At this size, every parameter spent on plumbing is one not spent on knowledge, and addition is the cheapest possible way to re-inject the input.

**How sure we are.** The choice of plain addition over Huginn's learned combiner was a design simplification and has not been compared against it here. What has been measured is stability. A model trained with an average of 4 loops, when run with 32, gets only slightly worse (error 4.375 against 4.200 at its best), and does not break down.

---

## Part 2: Inside a layer

Every layer, looped or not, has the same two-step structure:

```mermaid
flowchart LR
    x(["state in"]) --> n1["Normalize"]
    n1 --> attn["ATTENTION<br/>each token looks at<br/>earlier tokens"]
    attn --> a1(("+"))
    x --> a1
    a1 --> n2["Normalize"]
    n2 --> ff["FEED-FORWARD<br/>each token is processed<br/>on its own"]
    ff --> a2(("+"))
    a1 --> a2
    a2 --> y(["state out"])
```

*Attention* is where tokens exchange information: each token gathers what it needs from the tokens before it. The *feed-forward* step then processes each token separately; this is where most of a model's stored knowledge lives. The two `+` circles are *residual connections*: each step adds its result to its input, rather than replacing it.

### Decision 4. Normalize before each step ("pre-norm"), with RMSNorm

**What it is.** Before attention and before the feed-forward step, the numbers are rescaled to a standard size. The rescaling used is RMSNorm, the simplest kind: divide by the typical size of the numbers, then multiply by a learned scale. One more RMSNorm sits just before the output head.

**Why.** Deep networks are hard to train because numbers can grow or shrink as they pass through many layers. Normalizing before each step keeps every step's input at a predictable scale. This matters more for a looped model than for an ordinary one: the same layers are applied up to 16 times in training, so anything that grows a little per pass would grow a lot. Putting the normalization *before* each step, and leaving the residual path untouched, is the arrangement modern language models have settled on because it trains reliably without careful tuning. RMSNorm is preferred over the older LayerNorm because it does the same job with less arithmetic.

**What it costs.** Almost nothing: 2,304 parameters in total.

**How sure we are.** Standard practice, taken on trust.

### Decision 5. Attention with fewer key/value heads (grouped-query attention)

**What it is.** Attention is split into several *heads*, each of which can look for a different kind of relationship. A head has three parts: a *query* (what am I looking for?), *keys* (what does each earlier token offer?), and *values* (what does it pass along?). LoopMind has 4 query heads but only 2 sets of keys and values; each pair of query heads shares one set.

**Why.** It saves parameters. The key and value parts are half the size they would otherwise be, which cuts each attention block from 262,144 parameters to 196,608, a saving of a quarter. Larger models use the same trick mainly to save memory when generating text; here the point is the parameter budget.

**What it costs.** The four heads are slightly less independent, because pairs of them see the same keys and values.

**How sure we are.** Taken on trust from larger models. Not compared here against full attention.

### Decision 6. Rotary position embeddings (RoPE)

**What it is.** Attention by itself has no sense of word order. RoPE supplies it by rotating each token's query and key by an angle that depends on its position, so the match between two tokens depends on how far apart they are.

**Why.** It encodes *relative* distance ("three words back"), which is what language mostly cares about. It adds **zero parameters**, unlike a learned table of positions, which would cost 262,144 parameters for a 1,024-token window. And it is applied inside attention on every pass, so the looped core keeps its sense of order however many times it runs.

**A detail.** The setting `θ = 1,000,000` controls how slowly the slowest rotation turns. The value follows recent models that use large values, rather than the original 10,000.

**How sure we are.** RoPE is standard and taken on trust. The value of θ was not tuned in this project.

### Decision 7. SwiGLU feed-forward blocks, and no bias terms

**What it is.** The feed-forward step widens each token's vector, applies a smooth switch-like function, and narrows it again. SwiGLU is a version in which one half of the widened vector acts as a gate on the other half. The ordinary (prelude and coda) layers widen from 256 to 768. No linear map in the model has a *bias*, a constant added to its output.

**Why.** SwiGLU is the feed-forward design used by most current language models, because it tends to give slightly better results than the older design at the same parameter count. The width of 768 is the conventional size for it: two-thirds of four times the model width, rounded up. Dropping biases removes a few thousand parameters that normalization makes largely redundant, and keeps the arithmetic simple.

**How sure we are.** Standard practice, taken on trust. One consequence was checked: a width of 768 makes the model 260,608 parameters larger than the project's original estimate, and the parameter count in the code is tested against the exact figure.

---

## Part 3: The mixture of experts

In the two core layers, the feed-forward step is not one block but a *mixture of experts*.

```mermaid
flowchart TB
    tok(["one token's vector"]) --> router["ROUTER<br/>scores all 32 experts"]
    router --> pick["Keep the top 2<br/>rescale their scores to sum to 1"]
    pick -->|"weight 0.7"| e7["Expert 7"]
    pick -->|"weight 0.3"| e19["Expert 19"]
    pick -.->|"not used for this token"| rest["30 other experts"]
    tok --> e7
    tok --> e19
    e7 --> mix(("weighted<br/>sum"))
    e19 --> mix
    mix --> out(["feed-forward output"])
```

### Decision 8. Many small experts, few used per token

**What it is.** Each core layer holds 32 small SwiGLU blocks, the *experts*, each 128 wide. For every token, a *router* picks 2 of them. Only those 2 run for that token; their outputs are blended using the router's scores.

**Why.** This is the second way LoopMind separates what the model *stores* from what it *computes*. The experts hold 6.3 million parameters, nearly two-thirds of the model. But any one token uses only 2 of 32 in each core layer, about 393,000 parameters. So the model can keep specialized knowledge for different kinds of text (the hope is that some experts handle numbers, some handle names, and so on) without paying for all of it on every token. There is a specific reason to pair this with looping: a looped core has few distinct layers, so by itself it would have little room to store knowledge. Wide, sparse experts give that room back. This pairing follows a 2024 paper, MoEUT (Csordás et al.), which found that shared-layer models need exactly this to compete with ordinary ones.

**Why 32 experts of width 128, choosing 2.** The 2 chosen experts together are 256 wide, the same as the model's own width, so each token gets a moderate amount of feed-forward work. This is much sparser than MoEUT itself, which keeps 12 to 24 experts of the same width active per token, scores them independently instead of making them compete, and reports that more active experts always helped. The ordinary layers here are also three times as wide (768) as the core's active path. Many small experts, rather than a few large ones, allow finer specialization and more possible pairings: 32 experts give 496 different pairs.

**What it costs.**
- **Stored but idle parameters.** For any one token, 5.9 million of the model's 9.9 million parameters sit unused.
- **Training cost.** In this implementation every expert is still *evaluated* for every token during training, and the unused results are multiplied by zero. That is simpler and faster on a GPU for experts this small, but it means the sparsity saves no compute here. It is a statement about which parameters *matter* to a token, not about time saved.
- **A new failure mode.** The router can collapse onto a few favorite experts; see Decision 10.

**How sure we are.** The idea is taken from MoEUT, but the settings are not: top-2 of 32 is this project's choice, and a narrow active path is one of the leading suspects for why the looped model underperforms ([next-steps.md](next-steps.md)). This project has not compared it against a core with ordinary feed-forward blocks of the same size, so whether the experts actually specialize, or earn their parameters, is **not yet shown here**.

### Decision 9. Choose the experts again on every pass

**What it is.** The router runs afresh on each pass through the core. A token might use experts 7 and 19 on the first pass and experts 3 and 22 on the second.

**Why.** The state changes from pass to pass, so what the token needs changes too. If the choice were fixed after the first pass, every pass would apply the same 2 experts, and the loop would be repeating one narrow computation. Choosing again lets the same two layers act like *different* layers at different depths: the weights are shared, but the active sub-network is not. That is the main answer to the worry in Decision 1 that shared layers cannot specialize by depth.

**What it costs.** One small router computation per pass, which is negligible.

**How sure we are.** A design choice that follows from the reasoning above. It has not been compared with fixed routing in this project.

### Decision 10. A penalty that keeps all experts in use

**What it is.** A small extra term in the training objective, called a *load-balancing loss*, that is lowest when tokens are spread evenly across the experts. It is weighted at 0.01 next to the main prediction objective.

**Why.** Left alone, routing tends to collapse. An expert that is picked slightly more often gets more training, becomes better, and is picked even more, until a handful of experts do everything and the rest are dead weight. The penalty pushes back against that. The formula is the one from Google's Switch Transformer (Fedus et al., 2022).

**What it costs.** It pulls slightly against the main objective: sometimes the best expert for a token is an over-used one. A weight of 0.01 keeps that pull weak.

**How sure we are.** The training logs record, for every step, which share of the routing goes to the busiest expert in each core layer. A perfectly even split would be 3.1% each (1 in 32). At the end of the first 50M-token run, the busiest expert in a layer took 3.4–3.9% and the least used 2.4–2.8%, so every expert is in use and none dominates. The weight 0.01 itself was not tuned.

---

## Part 4: How the loop is trained

### Decision 11. A random loop count for each training example

**What it is.** During training, each piece of text gets its own loop count, drawn at random: 4 on average, never fewer than 1 or more than 16. (The draw is from a *Poisson distribution*, a standard way to pick whole numbers around an average.)

**Why.** If the model always trained with exactly 4 loops, it would learn to produce a good answer after exactly 4 and would have no reason to behave sensibly at 3 or 6. Training across a range teaches it that the state should be usable after *any* number of passes, and that more passes should improve it. That is what makes the loop count a dial rather than a fixed setting.

**Why an average of 4.** It is a compromise with the hardware. Every extra loop costs training time, and this project trains on one laptop GPU. The Huginn paper trained with an average of about 32, on a supercomputer.

**What it costs.**
- **Batching.** GPUs are fastest when they process many examples in one go, but examples with different loop counts cannot share a pass through the core. So LoopMind trains on **one sequence at a time** and adds up the results of 32 sequences before each update. That is slower than a normal training setup.
- **Limited range.** With an average of 4, the model almost never trains with more than 8 loops.

**How sure we are.** Partly measured. The model does work across loop counts and stays stable far past its training range (Decision 3). But so far **more loops than the training average do not help**: on unseen text, error is lowest at 4 loops and slightly higher at 8, 16, and 32. One of the whitepaper's comparison models trains with an average of 8 to find out whether deeper training moves that optimum.

### Decision 12. Learn from only the last four passes

**What it is.** Training works by tracing how each parameter contributed to the error and adjusting it, a process called *backpropagation*. LoopMind traces back through only the **last 4 passes** of the loop. Earlier passes are computed but treated as fixed.

```mermaid
flowchart LR
    e(["e"]) --> p1["pass 1"] --> p2["pass 2"] --> p3["pass 3"] --> p4["pass 4"] --> p5["pass 5"] --> p6["pass 6"] --> p7["pass 7"] --> out(["prediction<br/>and error"])
    out -.->|"learning signal flows back<br/>through the last 4 passes only"| p4
    classDef frozen fill:#eeeeee,stroke:#999999,color:#555555
    class p1,p2,p3 frozen
```

*An example with 7 passes. The grey passes run forward but receive no learning signal.*

**Why.** Tracing back through a pass requires keeping all of that pass's intermediate numbers in memory. Tracing through 16 passes would need four times the memory of tracing through 4, and the GPU has 8 GB. Limiting it to the last 4 fixes both the memory and the time per example, however many passes run. The weights are shared, so the last 4 passes still train the same two layers that ran in the earlier ones. This is called *truncated backpropagation* and comes from the Huginn paper, which used the last 8.

**What it costs.** The model never gets a direct learning signal about how an early pass affects the final answer many passes later. It learns "given whatever state I am in, improve it", which is arguably what a loop should learn anyway.

**How sure we are.** The memory behavior was measured. An early version kept the early passes' numbers in memory even though it did not use them, and a training run crashed when a rare long loop came up. After the fix, peak GPU memory is 4.4 GB whether the loop runs 2 times or 13, where the old version used 7.6 GB or ran out. Whether 4 is the best number of passes was not tested.

---

## Part 5: Text in and out

### Decision 13. A small custom tokenizer: 6,400 tokens

**What it is.** The tokenizer's vocabulary has 6,400 entries. It is a *byte-level BPE*: it starts from single bytes and learns the most common combinations, so common words become one token and rare words split into pieces. It was trained for this project on about 200 MB of English text of the same kinds the model trains on.

**Why.** The embedding table has one row per token, and each row is 256 numbers. Large models use vocabularies of 50,000 to 200,000 tokens; at 50,000, the table alone would be 12.8 million parameters, more than this whole model. At 6,400, it is 1.6 million, a sixth of the budget. The size follows MiniMind, the small-model project whose training pipeline LoopMind is modelled on. Because it works on bytes, the tokenizer can encode any text at all and decode it back exactly, with nothing lost.

**What it costs.** Text takes more tokens. With a small vocabulary, words split into more pieces, so the same passage uses more of the 1,024-token window and takes more steps to generate. Non-English text is expensive: a Chinese character costs about 3 tokens. That is one reason the project keeps to English.

**How sure we are.** The size was not compared against alternatives.

### Decision 14. One table for both input and output ("tied embeddings")

**What it is.** The table that turns token ids into vectors at the input is reused, flipped around, to turn the final state into token scores at the output.

**Why.** Without sharing, the output would need its own table of the same size, another 1.6 million parameters. Sharing saves that 16% of the model. It is also a reasonable constraint in itself: tokens that mean similar things should be similar both as inputs and as predictions.

**How sure we are.** A long-standing standard technique, taken on trust.

### Decision 15. A 1,024-token window

**What it is.** The model can see at most 1,024 tokens at once, roughly 600–700 English words.

**Why.** Attention's cost grows with the square of the window length, and memory grows with it too. A window of 1,024 is long enough for a question and a substantial answer, and short enough to train on a laptop GPU with room for 16 loop passes.

**What it costs.** Longer conversations must be cut. In the chat data, conversations that do not fit keep their first turns and drop the rest.

---

## Part 6: Engineering choices that shape the results

These are not part of the model's mathematics, but they decided what could be built and measured.

### Decision 16. Full-precision numbers (f32)

**What it is.** Every parameter is stored as a 32-bit number, rather than the 16-bit formats often used to speed up training.

**Why.** A 16-bit run was tried and failed, and the reason is specific to small updates. In 16-bit, numbers near 1.0 can only change in steps of about 0.008. Many of this model's training updates are far smaller than that, so they would round away to nothing and the affected parameters would never move. Larger systems avoid this by keeping a hidden 32-bit copy of the weights; the framework used here updates the 16-bit numbers directly. Since the model is tiny (the weights and optimizer state together are about 160 MB), 32-bit costs almost nothing.

**How sure we are.** Measured: the 16-bit attempt produced invalid results on its first step, and the analysis of why is in [pretrain.md](pretrain.md).

### Decision 17. Evaluate all experts as one wide block

**What it is.** Instead of running 32 small expert computations one after another, the code joins the experts' weights into one wide block, runs it once, and zeroes out the experts that were not chosen. The result is mathematically identical.

**Why.** A GPU is slow at many tiny jobs and fast at one large one. The original version issued about 100 tiny operations per layer per pass, and the GPU spent most of its time waiting for instructions. The joined version raised training speed from about 4,100 to about 12,000 tokens per second.

**How sure we are.** Measured, and a test checks that the joined version gives the same outputs and the same learning signal as the one-by-one version, to five decimal places.

### Decision 18. Written in Rust, on the Burn framework

**What it is.** The whole project — tokenizer, data preparation, training, evaluation, and the chat server — is written in the Rust programming language using a machine-learning library called Burn, rather than the usual Python and PyTorch.

**Why.** The project set out to build a complete language-model pipeline in one language with no Python at training time. Early on, Burn was compared with a second Rust library, Candle, on one core layer; Burn was about 1.3 times faster on that test, and the model already ran on it. To make sure the Rust model computes what it should, a tiny version is checked against a reference written in PyTorch, and the two agree to within one part in a million.

**What it costs.** Rust's machine-learning tools are less mature. Several things that come for free in PyTorch, such as mixed 16/32-bit training, had to be worked around (Decision 16).

### Decision 19. No cache when generating text

**What it is.** When the model writes an answer, it produces one token at a time. Most systems remember their intermediate results for the text so far (a *KV cache*) so each new token is cheap. LoopMind recomputes everything for each new token.

**Why.** Simplicity. A cache for a looped model has to store results for every pass, and the model is small enough that recomputing is tolerable: answers stream at about 24–35 tokens per second on the laptop GPU.

**What it costs.** Generation is slower than it could be, and gets slower as the answer grows. This is the reason the benchmark figures in the whitepaper measure accuracy and not speed.

---

## Where the parameters go

| Part | Parameters | Share | Used per token? |
| --- | ---: | ---: | --- |
| Embedding table (shared with the output head) | 1,638,400 | 16.5% | one row |
| Attention, 4 layers | 786,432 | 7.9% | all |
| Ordinary feed-forward, prelude and coda | 1,179,648 | 11.9% | all |
| Experts, 2 core layers × 32 | 6,291,456 | 63.5% | 2 of 32 per layer (393,216) |
| Routers | 16,384 | 0.2% | all |
| Normalization | 2,304 | 0.02% | all |
| **Total** | **9,914,624** | | **2,377,984 active per pass** |

Almost two-thirds of the model is experts, and for any one token most of them are idle. That is the design working as intended: a large store, a small active path.

## How the choices fit together

The decisions are not independent. Each one covers a weakness that another creates:

```mermaid
flowchart TB
    goal["Goal: the most capable model in ~10M parameters"]
    goal --> looping["Loop a shared core<br/>(depth without parameters)"]
    looping -->|"problem: few layers,<br/>little room for knowledge"| moe["Wide, sparse experts<br/>(storage without per-token cost)"]
    looping -->|"problem: same weights<br/>at every depth"| reroute["Choose experts again each pass<br/>(different sub-network per depth)"]
    looping -->|"problem: state can drift<br/>over many passes"| inject["Add the input back each pass<br/>+ normalize before each step"]
    looping -->|"problem: memory grows<br/>with loop count"| bptt["Learn from the last 4 passes only"]
    looping -->|"want: loop count as a dial"| rand["Random loop count in training"]
    moe -->|"problem: router collapses<br/>onto a few experts"| bal["Load-balancing penalty"]
    goal --> small["Spend few parameters on plumbing"]
    small --> tied["Shared input/output table"]
    small --> vocab["6,400-token vocabulary"]
    small --> gqa["Fewer key/value heads"]
    small --> rope["Position by rotation: 0 parameters"]
```

## What is and is not established

**Measured in this project**
- The looped model trains stably and works at any loop count from 1 to 32.
- For a model trained with an average of 4 loops, 4 loops is best; 1 loop is clearly worse.
- Looping far past the training range degrades results gently instead of breaking them.
- The experts are used evenly.
- Memory does not grow with loop count; full precision is necessary in this framework; joined experts are three times faster.

**Being measured now** (the [whitepaper](whitepaper.md) pipeline)
- Whether looping beats the same model without the loop.
- How a looped core compares with distinct layers at equal compute.
- Whether training with deeper loops makes extra loops useful at test time.
- All of the above again at ten times the training data.

**Not tested, and taken from published work**
- The prelude and coda; pre-norm with RMSNorm; grouped-query attention; RoPE and its θ; SwiGLU and its width; the vocabulary size; the expert count, width, and top-2; the balance weight of 0.01; backpropagating through 4 passes rather than some other number.
- Whether the experts specialize in any human-recognizable way.
- Whether plain addition is as good as Huginn's learned way of re-injecting the input.

A fair summary: the architecture is a careful combination of published ideas, sized for a laptop. The project's own contribution is testing whether that combination pays off at 10 million parameters, a scale the original papers did not study.

## Glossary

| Term | Meaning |
| --- | --- |
| **Token** | A piece of text, usually a word or part of a word, that the model treats as one unit. |
| **Parameter** | One of the numbers the model learns during training. "9.9M parameters" is the model's size. |
| **Layer** | One processing stage: attention followed by a feed-forward step. |
| **Attention** | The step where each token gathers information from earlier tokens. |
| **Head** | One of several parallel attention mechanisms inside a layer. |
| **Feed-forward** | The step that processes each token on its own; most stored knowledge lives here. |
| **Residual connection** | Adding a step's output to its input instead of replacing it. |
| **Normalization** | Rescaling numbers to a standard size so training stays stable. |
| **Embedding** | The vector of numbers that stands for a token inside the model. |
| **Expert** | One of 32 small feed-forward blocks in a core layer. |
| **Router** | The small component that picks which experts a token uses. |
| **Loop count (`r`)** | How many times the core runs. Chosen freely when using the model. |
| **Pass** | One run through the two core layers. |
| **Training** | Adjusting the parameters so the model predicts text better. |
| **Pretraining** | The first, long stage of training, on plain text. |
| **SFT** | Supervised fine-tuning: a second stage on question-and-answer conversations, which teaches the model to respond as an assistant. |
| **Backpropagation** | The method that works out how to adjust each parameter from the error. |
| **Loss** | The model's error on a piece of text; lower is better. "Held-out loss" is measured on text the model never trained on. |
| **Benchmark** | A fixed set of questions used to compare models. |
| **Chance** | The score random guessing would get, for example 25% on four-choice questions. |
| **GPU** | The graphics processor that does the training arithmetic. |

## Sources

- Geiping et al. (2025), *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* — the looped prelude/core/coda design ("Huginn").
- Csordás et al. (2024), *MoEUT: Mixture-of-Experts Universal Transformers* — wide sparse experts inside shared layers.
- Fedus, Zoph, and Shazeer (2022), *Switch Transformers* — the load-balancing penalty.
- Dehghani et al. (2019), *Universal Transformers* — the original shared-layer transformer.
- Jingyao Gong, [MiniMind](https://github.com/jingyaogong/minimind) — the small-model training pipeline this project follows.

Full references are in the [whitepaper](whitepaper.md#references). The exact settings are in [`configs/default.toml`](../configs/default.toml), and the model code is in [`crates/loopmind-model/src/`](../crates/loopmind-model/src/).
