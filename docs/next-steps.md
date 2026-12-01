# Next steps if this does not work

Written 2026-11-28, while the whitepaper pipeline ([whitepaper.md](whitepaper.md)) is still running. It sets out, in advance, what "not working" would look like, how to tell a flawed idea from a flawed recipe, and what to do in each case. Deciding this before the results are in keeps the conclusions honest.

For the design itself, see [architecture.md](architecture.md).

## Where things stand

The first controlled comparison is in, and it goes against the looped design.

Two models with the **same 9.9M parameters**, trained on the **same 50M tokens** with the same settings:

| Model | Held-out loss (lower is better) | Training speed |
| --- | ---: | ---: |
| LoopMind, at its best loop count (4) | 4.200 | 11,700 tokens/s |
| The same model with the loop turned off | **4.138** | **26,000 tokens/s** |

The no-loop model is 0.062 nats better (about 6% lower perplexity) and trains 2.2 times faster. It was ahead at every checkpoint from step 200 on.

Three cautions before reading too much into this:
- **One seed.** How much a rerun moves these numbers is not yet measured. A second seed of both models is in the pipeline.
- **Little data.** 50M tokens is 5 tokens per parameter. Both models are far from trained. The gap could close, or widen, at 500M.
- **Benchmarks say nothing yet.** After 50M tokens, both models score at chance on seven of eight standard benchmarks, so loss is the only instrument sensitive enough to compare them.

The other open questions are still being measured: the 10-layer model with distinct layers, LoopMind trained with deeper loops, and everything again at 500M tokens.

**Update, 2026-11-29.** The first suspect below turned out to be right. Normalizing the state after the input is re-added brings the looped model to 4.089, ahead of the no-loop model's 4.138 ([whitepaper.md, Section 5.4](whitepaper.md#54-recipe-ablations)). A fixed loop count helps a little at that count (4.165); full backpropagation does not (4.195). The pipeline has moved on to a second round of looped variants built on those results. The rest of this page is kept as written, as the record of what was planned before the results.

**Second update, 2026-11-29, midday.** Round two is partly done. Each result is one run at 50M tokens ([whitepaper.md, Section 5.4](whitepaper.md#54-recipe-ablations)).

| Question this page raised | Run | Result |
| --- | --- | --- |
| Is it the loop or the norm that helps? | the state-normalized model trained to run once | 4.179. The looped model (4.089) leads its exact twin by 0.090, so it is the loop. |
| Do the two fixes combine? | fixed loops with state normalization | 4.205, worse than either alone. The later variants dropped the fixed count. |
| Are the experts too narrow? | 8 active experts, not 2 | 4.090 against 4.089. No difference. |
| Do routing flips hold training back? | soft routing, with no hard cut | 4.139, worse than hard routing. |
| Does the plain published recipe do better? | no re-injection, halved residuals, fixed 4 loops | 4.221, the worst looped model so far. |

**Third update, 2026-11-29 evening.** Round two finished. The remaining variants did not beat state normalization: plain recipe at 2 loops 4.128, deep supervision 4.112, sampled routing 4.176, averaged balance loss 4.092. The rules chose state normalization alone for the long runs, against the plain single-pass baseline.

Three fairness checks from below, with where they stand now:
- **Equal time: answered, against the loop.** Given the looped model's training time, the single-pass model reaches 3.507 against 4.089.
- **Rules 7–8 done.** Single-pass best **4.8e-3 → 3.654**; looped best **2.4e-3 → 3.637**. **`LR500_DIVISOR=1`**; both **`beta2=0.95`**. **`wp-500m-noloop` finished** (held-out **2.983**, BLiMP **66.8%**, mean **38.2%**, quick **36.5%**). **`wp-500m-loop` finished**: held-out best **r4 2.912** (lead **0.071**); bench mean **38.7%** at r4 (r1 37.8 … r32 38.5); BLiMP **69.2%** at r4 (r1 65.6 … r32 68.9); quick best **37.0%** at r1 (falls with `r`). Learning curves **paused for reboot** mid `curve-loop-4500` (loop/noloop 1500+3000 done); resume with `scripts/resume_all.sh`, then SFT.
- **The looped model's own seed spread.** Only the no-loop model has two seeds (0.003 apart).
- **Whether the experts earn their parameters.** No model with an ordinary feed-forward core has been trained.

## What "not working" means

There are three separate things that could fail. They need different responses, so it helps to name them.

| | Claim | It fails if… |
| --- | --- | --- |
| **A** | Looping beats not looping, at equal parameters | at 500M tokens the no-loop model's held-out loss is still lower, by more than the seed-to-seed spread |
| **B** | More loops at inference help | no model's loss or BLiMP score improves past its training-average loop count |
| **C** | The model is useful: it answers quick general questions | after 500M tokens and SFT, benchmarks are still at chance and chat answers are mostly wrong |

A and B are claims about the **architecture**. C is a claim about **scale**, and it can fail even if the architecture is fine. At 10M parameters, C is the most likely of the three to fail.

```mermaid
flowchart TB
    start["500M results are in"] --> qa{"A: does LoopMind beat<br/>the no-loop model<br/>at equal parameters?"}
    qa -->|"yes, beyond seed noise"| qb{"B: do extra loops<br/>at inference help?"}
    qa -->|"no"| diag["Run the recipe ablations<br/>(Section: Is it the idea or the recipe?)"]
    diag --> fixed{"Does any ablation<br/>close the gap?"}
    fixed -->|"yes"| rerun["Adopt the fix,<br/>rerun the 500M pair"]
    fixed -->|"no"| neg["Write the negative result<br/>and build the product model<br/>without the loop"]
    qb -->|"yes"| best["Paper: looping pays,<br/>and scales with compute"]
    qb -->|"no"| half["Paper: looping pays as extra depth,<br/>but not as a test-time dial"]
    rerun --> qa
    best --> qc{"C: is the model<br/>useful for quick questions?"}
    half --> qc
    neg --> qc
    qc -->|"yes"| ship["Ship the chat model<br/>alongside the paper"]
    qc -->|"no"| scale["Scale the data and the model,<br/>or narrow the task<br/>(Section: If the model is too weak)"]
```

## Is it the idea or the recipe?

If A fails, the first job is to find out whether looping itself is the problem, or the particular way this project trains it. Published work points to the recipe: MoEUT reports shared-layer models slightly beating standard ones at equal parameters (perplexity 18.30 against 18.97 at 44M parameters), and a looped model does more computation per token, so it should not lose to its own single-pass version. That it does lose here suggests something in the setup is costing more than the loop gives back. MoEUT's setup also differs from this one in ways that may matter: it keeps 12 to 24 experts active per token where LoopMind keeps 2, and it has no input re-injection, no random loop count, and no truncated backpropagation. A literature review of what makes looped models win or lose is in [the research notes](../supplementary/research/looped-moe-training.md).

There are four suspects. Each can be tested with one 50M-token run of about 80 minutes, compared against the two numbers in the table above.

### Suspect 1: the state grows with every pass

Each pass computes `s = Core(s) + e`. The core's layers already carry `s` forward (that is what a residual connection does), so the input `e` is added on top of everything that came before. After `r` passes the state holds roughly `r + 1` copies of `e`. Its size therefore depends on the loop count, and each pass's contribution shrinks relative to the growing total: the tenth pass changes the state proportionally much less than the second.

That would explain both observed problems: the loop helps less than it should, and extra loops stop helping.

The model this design follows, Huginn, avoids this. It combines state and input through a small learned layer and rescales the core's output with a normalization step on every pass, so the state cannot grow. LoopMind replaced the learned layer with a plain addition to save parameters, and has no normalization there ([architecture.md, Decision 3](architecture.md#decision-3-add-the-input-back-in-on-every-pass)). One caution from the Huginn paper itself: it says addition "works equally well for smaller models" and that at small scale all its normalization choices worked. So this suspect is plausible, not likely. It is a hypothesis, not a measurement.

**Test.** Normalize the state after re-injecting the input: `s = Norm(Core(s) + e)`. It costs 256 parameters and a few lines of code.

### Suspect 2: the random loop count

Training picks a different loop count for every example. The model must therefore be good after 1 pass, after 4, and after 9, with the same weights. The no-loop model has one job. Being ready to stop at any depth may be costing accuracy at every depth.

**Test.** Train with the loop count fixed at 4. If that model beats the no-loop one, the loop is fine and the randomness is the cost. The trade would then be explicit: a fixed-depth looped model that is better, or a variable-depth one that is flexible.

### Suspect 3: learning from only the last four passes

When an example runs more than 4 passes, the early ones get no learning signal ([Decision 12](architecture.md#decision-12-learn-from-only-the-last-four-passes)). They are trained only by sharing weights with the later ones.

**Test.** Cap the loop count at 8 and learn through all 8 passes. It needs only a config change. Memory should allow it, since an earlier version that kept 16 passes in memory peaked at 7.6 GB, but this has not been run.

### Suspect 4: too much looping for this little data

With 5 tokens per parameter, the model may not have enough signal to learn a good repeated step at all.

**Test.** Train with an average of 2 loops instead of 4. It is also cheaper. And the 500M runs already in the pipeline test the other side of this: whether ten times the data closes the gap.

### Order and cost

| # | Run | Change needed | Time |
| --- | --- | --- | ---: |
| 1 | Normalized re-injection | small code change | ~80 min |
| 2 | Fixed loop count of 4 | small code change | ~80 min |
| 3 | Learn through all passes (cap 8) | config only | ~100 min |
| 4 | Average of 2 loops | config only | ~50 min |

About five and a half hours for all four. They are built into the pipeline: the model options are `state_norm` and `fixed_loops`, the configs are `configs/whitepaper/*abl*`, and `scripts/whitepaper.sh` runs them before the 500M runs when `runs/whitepaper/ablations-first` exists, and after everything else when it does not. Each is judged the same way as everything else: held-out loss on the full validation split, against 4.138 for no loop and 4.200 for the current LoopMind.

**The recommendation is to run these before the 500M LoopMind run, not after.** That run takes about 12 hours. If one of these changes fixes the gap, the 500M run should use it: the pipeline adopts the best variant when it beats the current LoopMind by at least 0.02 nats. It does not try combinations of fixes; that would be a follow-up. If none does, the 500M pair is still worth running, because "it does not help at ten times the data either" is a much stronger statement than a result at 50M alone.

### What the literature review adds

After these four were chosen, a review of published work on looped and mixture-of-experts training ([research notes](../supplementary/research/looped-moe-training.md#2d-what-to-try-in-order)) suggested further candidates. In its order of priority:

1. **The plain recipe that works elsewhere.** A fixed 2 loops, backpropagation through both, no re-injection of the input, and residual branches scaled by a half. Several papers report a looped model beating its unlooped twin this way. If LoopMind still loses with it, the cause is the small data budget and not the recipe.
2. **A wider active path in the core.** The two experts a token uses are 256 wide together; the ordinary layers are 768 wide; MoEUT keeps 12 to 24 experts active. Try top-4 or top-6 of 32, and a core with ordinary feed-forward blocks as a control. This separates "the loop hurts" from "the experts are too narrow".
3. **A contractive re-injection.** Scale the state down a little on each pass before adding the input, with a learned factor below 1, so the state cannot grow. This is an alternative to the normalization in Suspect 1.
4. **Routing.** Route once and reuse the choice on later passes as a diagnostic: if that *helps*, routing flips are the problem. Then router noise in training, or a balance method that does not pull scores toward ties.
5. **Backpropagation depth that grows with the loop count.** The mean-8 model here was trained through only its last 4 passes. Its poor result may be that truncation and not the depth.

Since this was written, items 1, 2, and part of 4 have been built into the pipeline as "round two", along with soft routing and a loss on earlier passes; [whitepaper.md, Section 3](whitepaper.md#3-comparison-models) lists the variants and Section 4.6 the rules that choose among them. Routing once per token and the contractive re-injection are not in it.

### Fairness checks, whatever the outcome

- **Equal time, not just equal tokens.** The no-loop model trains 2.2 times faster. In the time LoopMind takes for 500M tokens, the no-loop model could see about 1.1 billion. A looped model has to beat *that* to be the better use of a GPU.
- **Seed spread.** No difference smaller than the gap between two seeds of the same model counts as a result.
- **The mixture of experts is untested too.** Both models compared so far have the same experts. Whether the experts earn their 6.3M parameters is a separate question, answered by training both with an ordinary feed-forward block of the same size.

## If extra loops never help (B fails)

This is the claim most likely to fail on a laptop budget: Huginn trained with an average of about 32 loops, eight times what is affordable here.

In order of cost:
1. **Deeper training.** Already in the pipeline: the model trained with an average of 8 loops.
2. **Fix the state growth** (Suspect 1). A state that keeps growing is a direct reason for later passes to matter less.
3. **Score every pass, not only the last.** Ask the model for a prediction after each pass and train on all of them. This tells every depth directly that it should be an improvement on the one before.
4. **Drop the claim.** A looped model with a fixed, well-chosen loop count is still a legitimate design. The paper then says looping is a way to buy depth, not a dial.

## If the model is too weak to be useful (C fails)

This is likely regardless of architecture, and it is better to expect it. A 10M-parameter model trained on 500M tokens is roughly a thousandth the size of the small open chat models, trained on a thousandth of the data. General knowledge questions are the hardest thing to ask of it. The TinyStories work showed that models this small can write fluent English, but only inside a narrow world of simple stories.

Options, cheapest first:

1. **Measure what it can do.** Standard benchmarks are at chance, so they cannot show progress. Build a test that matches the goal: a few hundred very simple questions with one-word answers ("What color is the sky?", "What is 2 + 3?", "What is the capital of France?"), scored by exact match. This is a day's work and makes every later step measurable.
2. **More data, using the fastest model.** If the no-loop model wins, it also trains 2.2 times faster: 1 billion tokens in about 11 hours, 2 billion over a weekend.
3. **Teach the task directly.** The SFT data is long, chatty answers. For "quick questions", fine-tune on short question-and-answer pairs, and include that kind of text in pretraining. Simple English Wikipedia is already in the mix for this reason.
4. **Narrow the promise.** "Answers simple factual and arithmetic questions in plain English" is achievable at this size. "General assistant" is not.
5. **A bigger model.** The 30M-parameter comparison model is being trained now. If it is clearly better at 50M tokens, a 25–30M model is the most direct route to a useful chatbot, and still trains on the laptop. It would no longer be "10M".

## What to publish in each case

A result does not have to be positive to be worth publishing. It has to be controlled and clearly stated. This project has the controls.

| Outcome | The paper says |
| --- | --- |
| Looping wins at 500M, and extra loops help | Recurrent depth with sparse experts works at 10M parameters, and scales with test-time compute. |
| Looping wins, extra loops do not help | Looping buys useful depth at fixed parameters, but the test-time dial needs deeper training than a laptop affords. |
| Looping loses, an ablation fixes it | Which part of the recurrent-depth recipe matters at small scale, and which simplification breaks it. This is the most useful outcome for other builders. |
| Looping loses, nothing fixes it | A negative result: at 10M parameters and up to 500M tokens, a plain model with the same parameters is better and twice as fast. Includes the full comparison and the ablations that were tried. |

In every case the paper keeps the same strengths: same-parameter and same-compute baselines, a rule for every decision written down before the run it decides, one revision recorded openly, and a pipeline anyone can rerun on a laptop.

What the paper should **not** claim in any case:
- that this is state of the art;
- that it is a useful general assistant;
- any difference smaller than the seed spread.

## Decision points

| When | What arrives | Decision |
| --- | --- | --- |
| Tonight, ~21:00 | 10-layer model and deeper-loop model at 50M | Whether to run the four ablations before the 500M LoopMind run |
| ~12 h after that run starts | LoopMind at 500M | Has more data closed the gap to the 50M no-loop curve's trend? |
| ~6 h later | No-loop at 500M | Claim A, at scale |
| After SFT | Both models as chatbots | Claim C; whether to build the quick-question test and scale up |
| Last stage | Second seed | Which differences are real |
