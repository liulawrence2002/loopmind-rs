# 2. The whitepaper program

From the 500M-token design on the morning of 2026-11-28 to the afternoon of 2026-11-29, while round two of the 50M-token search is still running. [Chapter 1](01-foundations.md) covers everything before. [Chapter 3](03-research-and-operations.md) covers the weight study, evolution strategies, the research notes and lab, and the operational incidents; they appear here only where they changed this program.

All times are Eastern (UTC-5). Commit hashes are those on `main`; both pull requests were rebase-merged, so hashes in older session notes differ. Run names (`wp-...`) are the pipeline's stage names. The run logs and reports under `runs/` are not committed (the folder is git-ignored); every number here comes from those files, the commits, or the docs they feed, and the paper repeats most of them.

## Summary so far

- **As first designed, looping lost.** At 50M tokens, LoopMind at its best loop count reached a held-out loss of 4.200. The same 9.9M parameters run once reached 4.138 and trained 2.2 times faster.
- **One change reversed that, and the gain belongs to the loop.** Normalizing the state after the input is added back (256 parameters) gave 4.089. The same normalized model trained to run once scored 4.179. Two seeds of the single-pass model differ by 0.003, so the selection threshold is 0.03.
- **Nothing else has helped.** Of eight round-two variants finished so far, none beat state normalization alone. Fixed loops, eight active experts, soft routing, the published plain recipe at 4 and 2 loops, and deep supervision were level or worse. An unshared 30M-parameter model at the same compute per token is still better (3.991). No model gains from looping beyond its training mean.
- **Every choice is made by a written rule, and every change to a rule is disclosed.** Rules were added or revised nine times in two days ([Section 8](#8-decision-log)). Each change came before the runs it decides, with one partial exception: the first ablation rule was replaced after the state-norm run's half-finished curve had been seen. The paper records when and why for each. The 500M single-pass baseline finished 2026-11-30 (held-out 2.983); the looped 500M run follows.

## Terms used below

- **`r`**: the number of times the shared core runs for a token. Training draws it per sequence (Poisson, mean 4, clamped to 1–16, gradients through the last 4 passes).
- **Held-out loss**: next-token loss in nats on the whole validation split of the 50M mix (480 sequences, 491,520 tokens, the same for every model), from `loopmind val-loss`. "Best" means the lowest over the `r` values scored.
- **In-training validation**: the loss logged every 100 steps on 64 validation sequences. The rules use it to check that a lead holds late in training.
- **The looped model, its twin, the single-pass baseline**: the configuration round two selects; the same model trained to run once; whichever single-pass model is stronger at 50M tokens ([whitepaper.md, Section 3](../whitepaper.md#3-comparison-models)).
- **T**: the margin a change must beat, `max(0.03, 2d)`, where `d` is the gap between two seeds of the no-recurrence model.
- **Stage boundary**: the moment one stage of `scripts/whitepaper.sh` ends and the next begins. Script and binary revisions went in only there (see [Section 7](#7-pipeline-script-revisions)).

## 1. Design: the 500M run, the question set, and the pipeline (2026-11-28 morning)

**10:26–10:34. What was asked.** The project owner asked for a general model that answers quick questions at the 10M scale, accurate enough to support a whitepaper on how the architecture behaves at low parameter counts. Then they asked for a 500M-token pretraining run to be designed and made ready, but not started, with the data found on Hugging Face. At 11:44 they set a standing goal: refine the strategy, automate what is needed, and keep building the model toward a publishable paper.

The reason for a longer run was in the earlier results ([chapter 1](01-foundations.md)): the first 50M-token model had seen about 5 tokens per parameter, and before SFT it could not finish "The capital of France is".

**10:59, `b7a0fc5`. The 500M design.** About 50 tokens per parameter instead of 5.

| Source | Share | Tokens | Why |
| --- | ---: | ---: | --- |
| FineWeb-Edu (`sample-10BT`) | 53% | 265M | educational web text, most of the knowledge |
| Cosmopedia v2 | 25% | 125M | synthetic textbook-style text |
| Simple English Wikipedia (new source, pinned revision) | 10% | 50M | short plain-language definitions of things |
| TinyStories | 10% | 50M | fluent simple English; down from 20%, since the target is questions, not stories |
| FABLE English text corpus | 2% | 10M | it holds only about 16M English tokens, too few for the earlier 10% |

- The mix became configurable (`[[pretrain.mix]]`), and older configs kept their fingerprints. Every source streams from its first row, so a 50M build of this mix is a prefix of the 500M one.
- The build took 631.6 s and wrote 499,998,720 training tokens and 4,997,120 validation tokens. Simple Wikipedia used 137,962 of its 241,787 articles ([data.md](../data.md#the-500m-mix)).
- `configs/pretrain-500m.toml`: 32,768 tokens per step, 15,259 steps, peak learning rate 6e-4 (doubled from the 50M run's 3e-4 by the square-root rule for a 4x batch, and never trained at), 300 warmup steps, validation every 250 steps at `r` up to 16, every checkpoint kept (62, about 7 GB) for learning curves ([pretrain.md](../pretrain.md#the-500m-run)).

**12:07, `f14f18f`. The pipeline and the paper draft.** This commit added `loopmind bench` (zero-shot log-likelihood scoring of ARC-Easy and -Challenge, PIQA, HellaSwag, SciQ, OpenBookQA, LAMBADA, and BLiMP, at each `r`), the comparison-model configs, and `docs/whitepaper.md`. The draft asked three questions:

1. At equal parameters, does looping the core beat running it once?
2. At equal compute, how does a looped shared core compare with a transformer whose layers are all distinct?
3. Does accuracy keep improving when the model loops more at inference than it did in training?

The comparison models, all at 50M tokens: no recurrence (the same layers trained at `r = 1`), an unshared 10-layer model (30.0M parameters, the same layer passes per token as LoopMind at `r = 4`), and LoopMind trained with a loop mean of 8. The draft fixed two decision rules before any run: the learning rate (rule 1) and the loop depth for 500M (rule 2, then on benchmark means). It left MiniMind's SFT rows out because their licence includes CC-BY-NC.

The pipeline ran seven stages in order: (1) the learning-rate pair, (2) the comparison runs with benchmarks, (3) the loop-depth choice, (4) 500M LoopMind, then the 500M no-recurrence baseline, (5) learning curves from every 6th checkpoint, (6) SFT of both 500M models and their evals, (7) a second seed of the main 50M pair.

How it works, then and now:
- Every stage leaves a marker in `runs/whitepaper/` (`<stage>.done`, `bench-<stage>.done`, later `val-<stage>.done` and `eval-<stage>.done`). Running the script again skips finished stages.
- A training stage resumes from its run's `latest.json` and trims `metrics.jsonl` back to that checkpoint. Failures are retried.
- Choices go into `runs/whitepaper/choices.env`, progress into `runs/whitepaper/pipeline.log` (timestamped, the main source for this chapter), and the current stage into `STATUS`. A lock file keeps a second copy from starting.
- When CUDA fails, as it does after a laptop suspend, the script probes again every 5 minutes.
- `scripts/whitepaper_report.py` rebuilds `runs/whitepaper/results.md` and the figures after every stage.

Three small commits followed before any training: `7e4f072` (12:26) set the SFT sample to 21% of the built split, `d784d10` (12:27) scored the 500M learning curve at `r = 8` as well, and `545478a` (12:30) drew the figures as dependency-free SVG.

## 2. First comparisons at 50M tokens (2026-11-28 afternoon and evening)

**12:26–12:38.** The pipeline started and waited for CUDA, which had failed after a suspend that morning; the driver reload is in [chapter 3](03-research-and-operations.md). Training began at 12:38.

**12:38–15:11. The learning-rate pair (rule 1).** LoopMind trained at peak 6e-4 (`wp-loop4`, 12:38–13:57) and at 3e-4 (`wp-loop4-lr3e-4`, 13:57–15:11). The final in-training validation at `r = 4` was 4.207 against 4.666. At 15:11 the rule chose 6e-4 for every later run. The independent review later noted that the winner sits on the edge of a two-point search, and that halving the rate cost seven times the gap under study, so 50M runs reward fast early learning.

**15:11–16:33. Benchmarks of the first model.** All eight tasks at six loop counts took 81 minutes. The mean over tasks was 28.7–29.2% at every `r`. BLiMP was 54.5% at `r = 1` and 55.9% at `r = 4`. Everything else was at chance, and LAMBADA near zero. BLiMP categories ranged from 75% to 24%, which random scoring would not produce, so the scorer was judged sound.

**16:33–16:42. Held-out loss becomes the measure; rule 2 is revised.** A benchmark mean could not separate two models at chance. The pipeline was stopped at a stage boundary for about 8 minutes. `loopmind val-loss` was added and run on the first model (4.200 at `r = 4`), a held-out-loss stage was added after every pretraining run, and rule 2 was changed from "benchmark mean better by 0.5 points" to "best held-out loss lower by 0.02 nats". The mean-8 model had not started (`f8fb9fd`, 16:42). The paper says so in Section 4.6.

| `r` | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoopMind (mean 4), held-out loss | 4.321 | 4.219 | **4.200** | 4.235 | 4.300 | 4.375 |

**16:40–17:15. The first same-parameter comparison went against the loop.** The no-recurrence model (`wp-noloop`) reached 4.138, 0.062 better than LoopMind's best, at 25,991 tokens per second against 11,697. It led at every validation from step 200. BLiMP was level (56.0% against 55.9%).

**16:57, 17:15.** Two documents followed. `f76b5fd` added [architecture.md](../architecture.md), every design choice explained for a general reader. Asked whether the model was state of the art, the session said no. At the owner's request it wrote [next-steps.md](../next-steps.md) (`f1df466`), before any fix was tried. It defines three claims and what failure of each would look like:
- A: looping beats not looping at equal parameters;
- B: more loops at inference help;
- C: the tuned model is useful for quick questions.

It names four suspects for the loss, each testable in one 50M run: the state growing with every pass under plain re-injection, the random loop count, gradients through only the last 4 passes, and too much looping for this little data.

**17:21, `62c2078`. Four recipe ablations and the first rule 3.** Model options `state_norm` (`s = RMSNorm(Core(s) + e)`) and `fixed_loops` were added, off by default. Configs were written for state norm, a fixed count of 4, full backpropagation with loops capped at 8, and loop mean 2. Rule 3 was written before any of them trained: the single best ablation replaces the 500M config if it beats the current choice by 0.02 nats, with no combinations. The owner had been asked whether the ablations should run before the 12-hour 500M run. Under the standing goal, the session made "ablations first" the default and gave a veto window until about 21:00: deleting `runs/whitepaper/ablations-first` would move them last.

**17:15–18:39. Unshared 10-layer model.** `wp-unshared` (30.0M parameters) reached 3.991 held-out loss and BLiMP 56.9%, at 10,129 tokens per second. This is the paper's only reading of question 2. The 500M runs do not include this model.

**18:45. Script revision installed** with the ablation stage and its marker (`a41e815`, 18:46).

**18:45–20:40. Loop mean 8 (rule 2 applied).** `wp-loop8` was best at `r = 8`, but 0.057 worse than mean 4's best and much worse at few loops. At 20:40 the rule kept mean 4. Its benchmarks (20:40–21:57) had means of 28.6–29.4%. From this run on, CPU study jobs shared the machine ([chapter 3](03-research-and-operations.md)). Training speeds after this point are not comparable with the first three runs. Losses are unaffected, since every run sees the same tokens in the same order.

| `r` | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loop mean 8, held-out loss | 4.568 | 4.359 | 4.272 | **4.257** | 4.287 | 4.337 |

**21:16.** A literature review with a fact-check (`30ec8ba`, [chapter 3](03-research-and-operations.md)) corrected three claims in the docs. Huginn also normalizes, and says plain addition works for small models. Its test-time gains are tabled only up to its training mean. MoEUT keeps 12 to 24 experts active, where LoopMind keeps 2. The paper gained a limitation listing these departures, and next-steps.md five more candidate changes. Those candidates became round two.

| 50M comparison | Params | Best held-out loss | BLiMP | Train tokens/s |
| --- | ---: | ---: | ---: | ---: |
| LoopMind, mean 4 | 9.91M | 4.200 (`r = 4`) | 55.9% | 11,697 |
| LoopMind, mean 8 | 9.91M | 4.257 (`r = 8`) | 55.6% | 8,085 |
| No recurrence | 9.91M | 4.138 | 56.0% | 25,991 |
| Unshared, 10 layers | 30.0M | **3.991** | 56.9% | 10,129 |

## 3. Recipe ablations and the design of round two (2026-11-28 night to 2026-11-29 early morning)

**21:57–23:24. State normalization (`wp-abl-statenorm`).** The partial curves were looked at while it trained. At step 300 its validation equalled the original's (5.421 against 5.422). By step 700 it led by 0.037 at `r = 4`. It finished at **4.089**: 0.111 better than without the norm, 0.049 better than the no-recurrence model, and flatter past the training mean (0.073 above its best at `r = 32`, against 0.175). BLiMP was 57.0% at `r = 4`.

**22:16–22:21. Direction.** Asked what to do given the results so far, the session recommended against spending the 12-hour 500M run on the looped model as it stood. It proposed running the 500M no-recurrence model next and a second round of cheap 50M tests, and reframing the paper as a controlled study. The owner chose to keep the looped core and the probabilistic expert weighting, aim for the best general model with them, and use subagents to revise the strategy. "Probabilistic weighting" was read as the mixture of experts, and soft routing was added to the variants for it.

**22:35. Independent strategy review** ([strategy-review.md](../../supplementary/research/strategy-review.md)). A subagent wrote it without seeing the session's ranking. It made five points:
- Its diagnosis, in order: the growing state, the random loop count, and hard top-2 routing inside a loop.
- It caught two problems. The balance loss was summed over passes, so the looped model carried about four times the single-pass model's penalty (logged 0.080 against 0.021). And the rules used a 0.02 threshold while the seed spread would be measured last.
- It proposed a micro-batch probe, a 50M search of seven variants on a fixed-loop base, and a selection rule with `T = max(0.03, 2d)`, a lead that must hold at steps 1,000 and 1,500, factor-by-factor choices, and one combination run.
- It proposed training the winner's single-pass twin at 500M first, as a rehearsal of the recipe over a full schedule.
- It proposed a fine-tuning recipe for quick answers ([Section 6](#6-fine-tuning-for-quick-answers)).

**22:38 and 22:50. Rules 3 to 5 replace the first rule 3** (`45e814c` puts the rules in code in `scripts/whitepaper_select.py`; `2098a9a` puts them in the paper). The paper records that the replacement came after the state-norm run's partial curve had been seen, and that the curve prompted the review. The fixed-loop, full-backpropagation, and loop-mean-2 ablations had not started.

**22:49, `07e6b89`. The 400-question easy set** ([evals/README.md](../../evals/README.md)). The standard tasks sit at chance, so this set gives a 10M model room to move. It holds 50 four-choice items in each of eight categories, with balanced answer positions and matched choice lengths. The 50M models score 33–35% on it against 25% chance. The items were written and reviewed by an AI model, not a person.

**23:26–00:56. Fixed loop count of 4 (`wp-abl-fixed4`).** 4.165 at `r = 4`: 0.035 better than the original there, and far worse elsewhere (4.869 at `r = 1`, 4.591 at `r = 32`).

**00:56–02:24. Full backpropagation, cap 8 (`wp-abl-fullbptt`).** 4.195. Truncating gradients to the last 4 passes was not what held the model back.

**02:22–02:25. Round-two code and script.** `5a58a78` added the variant options: no re-injection, scaled residuals, soft and sampled routing, deep supervision, the averaged balance loss, and batching rows that share a loop count. All are off by default. Four existing checkpoints scored bit for bit as before under the new binary. The plain variants were set to a fixed loop count equal to the backprop window, because without re-injection the first layer is trained only through that window. The round-two script and binary went in at the 02:24 boundary (`1e8d1c5`). A "route once" diagnostic was not included: the existing flag for it turned out never to be read by the forward pass (`fae8a8d`).

**02:24–03:23. Loop mean 2 (`wp-abl-loop2`).** 4.188 at `r = 2`, a little over half the training time of mean 4, and faster degradation with more loops (4.498 at `r = 32`).

**03:23. Rule 3 applied.** Fixed loops were kept (4.165, within 0.03 of 4.200) and state norm adopted (4.089, lead held). So every round-two variant would start from fixed loops plus state norm, two settings that had only ever been trained apart.

**03:23–03:51. Second seed of the no-recurrence model (`wp-noloop-s7`).** 4.141 against 4.138, so `d = 0.003` and `T = 0.03`. BLiMP differed by 1.1 points between the seeds (56.0% and 57.1%), as much as most differences between models, so BLiMP cannot rank 50M models.

**03:52. Micro-batch probe.** One sequence per forward pass trained at 11,326 tokens per second, two at 9,690 (14% slower), and four ran out of memory (Section 4.2 of the paper). `R2_BATCH=1`. This removed the reason rule 3 gave for keeping fixed loops.

| Ablation (one change to LoopMind, mean 4) | `r = 1` | `r = 2` | `r = 4` | `r = 8` | `r = 32` | Best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| As designed | 4.321 | 4.219 | 4.200 | 4.235 | 4.375 | 4.200 |
| State normalized after re-injection | 4.217 | 4.129 | **4.089** | 4.108 | 4.162 | **4.089** |
| Fixed loop count of 4 | 4.869 | 4.329 | 4.165 | 4.253 | 4.591 | 4.165 |
| Gradients through all passes, cap 8 | 4.328 | 4.220 | 4.195 | 4.224 | 4.375 | 4.195 |
| Loop mean 2 | 4.221 | 4.188 | 4.216 | 4.290 | 4.498 | 4.188 |
| *No recurrence, for reference* | 4.138 | | | | | 4.138 |

## 4. Round two (2026-11-29)

From about 03:10, at the owner's request for continuous improvement, a self-paced loop checked the pipeline, wrote up each result against the rules, and staged changes for the next boundary. Every round-two run below is one seed at 50M tokens. Held-out loss was scored at `r` = 1, 2, 4, 8, 16. BLiMP and the easy set were scored at `r` = 1, 2, 4, not the full six-`r` sweep, following the review.

**03:52–05:17. Top-8 on the fixed-loop, state-norm base (`wp-r2-w8`).** 4.141 against 4.089 for state norm alone. It trailed at steps 1,000 (4.306 against 4.292) and 1,500 (4.149 against 4.111), so it was not adopted. The run differed from the best ablation in two settings at once, eight experts and a fixed count, and no run separated them.

**05:18. Script revision**: the second-seed stage now repeats the chosen long-run model and its twin, not the original LoopMind pair (`45e3e43`).

**05:20, `9240997`. The base control is added.** The next variant, soft routing on the same base, had started at 05:17 and again at 05:18. It was stopped within two minutes both times and never trained. In its place the base alone (fixed loops, state norm, two experts) trained first. The control changes no rule. If rule 4 ends at the base, it serves as rule 4's "one more 50M run".

**05:55, `9f1b426`. What the control decides, written before its result.** This was written while the control was at about step 700 of 1,526, before its loss or curve had been read. If the control is more than 0.01 worse than state norm alone, the untrained variants drop the fixed count (the plain recipes keep theirs). The untrained variants keep 8 experts only if top-8 beat the control. `b4c1970` (05:56) put this in code, and changed runs are named `wp-r2b-...` so a name always says which settings it had.

**05:20–06:48. The control (`wp-r2-base`): the two ablations that each helped do not combine.** 4.205, no better than the original design and 0.116 worse than state norm alone. It trailed at step 1,000 (4.378 against 4.292) and at step 1,500 (4.211 against 4.111), so this was not a late accident. The fixed count was dropped. The paper offers one reading of why and marks it untested.

**06:48. Script and binary revision, and the width refinement** (`ff008f6`, 06:49). Top-8 had beaten the control (4.141 against 4.205), but on a base no longer in use, so the width test pointed at the wrong comparison. The rule was refined once, before any later variant trained. Top-8 is trained again on the new base, and the later variants keep 8 experts only if that run beats state norm alone. The script now re-reads the variant list after every run, so it follows results without a restart. The binary gained chat-format scoring. The old soft variant had started once more at 06:48:20 under the old script and was stopped at once.

**06:48–08:07. Top-8 on the state-norm base (`wp-r2b-w8`): width makes no difference.** 4.090 against 4.089, with loop curves within 0.01 at every `r`. It led slightly in the in-training readings (4.283 against 4.292 at step 1,000, 4.106 against 4.111 at 1,500), but the rule takes 8 experts only if the held-out loss is lower, and it was 0.001 higher. The later variants and the paper's active-parameter count stay at 2 experts. The 0.064 that width bought on the fixed-loop base looks like a repair of that base.

**08:07. Script revision**: the SFT stage tunes both 500M models on two mixes ([Section 6](#6-fine-tuning-for-quick-answers); `f54b096`).

**08:07–09:11. Soft routing (`wp-r2b-soft`): worse than the hard cut.** Every expert weighted by its router probability, with no top-2 cut, reached 4.139, 0.050 behind hard routing at every `r` and behind at steps 1,000 and 1,500. It trained about a third faster (15,249 tokens per second), since it skips the selection. The weight study had found hard routing makes the model discontinuous in its weights and suggested this might hold training back ([chapter 3](03-research-and-operations.md)). This run tested the simplest remedy, and the result went against that hypothesis.

**08:40, `fc5d481`.** The abstract gained interim results, and Section 5.3 (equal compute) was filled in.

**09:12–10:36. Plain recipe, fixed 4 loops (`wp-r2b-plain4`).** No re-injection, residual branches halved, two experts, no state norm. It reached 4.221 at `r = 4`, the worst looped model so far, and fell apart away from 4 loops (5.007 at `r = 1`, 5.013 at `r = 16`).

**10:16, `8d7db18`. A gap in the headline comparison.** The best looped model had the norm; the single-pass model it beat did not. The 0.049 lead could have come from the norm. The paper's abstract was qualified ("not safe until it is in"), and Section 4.6 records a second control: the state-norm model run once. It changes no rule. It is the chosen model's twin if rule 4 ends at state norm alone, and from then on the chosen model's twin is trained at 50M before the 500M runs, not after.

**10:37. Script revision** (`6f606b1`). The 2-loop plain run had started at 10:36:51; it was stopped and the control trained first.

**10:37–11:10. State norm, run once (`wp-statenorm-noloop`): the norm helps only with the loop.** 4.179: 0.041 worse than the no-recurrence model without the norm, and 0.090 worse than the same model looped. It trailed the plain single-pass model at steps 1,000 (4.333 against 4.299) and 1,500 (4.185 against 4.146). The headline claim stands, and the abstract was restored (`9ee7426`, 11:11). It trained at 31,851 tokens per second, so the looped model costs 2.3 to 2.8 times the training time per token of the single-pass models.

**11:10. Binary revision**: the stricter generated-answer score ([Section 5](#5-evaluation-changes)).

**11:10–13:10. Plain recipe, fixed 2 loops (`wp-r2b-plain2`).** Two disruptions hit this run ([chapter 3](03-research-and-operations.md)). A thermal clamp near 11:24 cut its speed by more than half for about 20 minutes. Then the work was paused at about 11:59 and resumed at 12:53 from the step-1,250 checkpoint. Neither changes a loss. It reached 4.128 at `r = 2`: level with state norm at 2 loops (4.129), 0.039 behind state norm's best, and 0.010 ahead of the no-recurrence model, inside T. It is not adopted. It is the cheapest looped model (about 20,000 tokens per second when not throttled) and unusable at any other loop count (5.947 at `r = 16`).

**12:00–12:02.** Documentation only: a round-two summary in next-steps.md (`777ddfd`), Section 5.5 extended to all four training means (`7609e22`), and a limitation that the mixture of experts is never compared with a core that has none (`8402d60`).

**13:12, `f6fa45f`. Rule 5 is revised.** Rule 5 named the chosen model's twin as the 500M opponent. That twin, for the likely choice, scored 4.179, worse than the plain no-recurrence model's 4.138. Keeping the rule would have measured the looped model against a handicapped single pass. The 500M baseline is now the stronger of the two at 50M tokens. The revision was made before any 500M run and can only make the comparison harder for the looped model. **13:13**: the script went in at step 31 of the deep-supervision run, costing about a minute of training (`10e4824`).

**13:47–13:49. Rule 6: equal training time.** The looped model led at equal tokens, but single-pass models train 2.3 to 2.8 times faster per token, and nothing in the plan measured equal time. Rule 6 (`80249d8`) was written before the run it decides:
- the single-pass baseline trains once more at 50M scale, for as many steps as fit in the looped model's training time;
- the two speeds are measured back to back just before;
- the extra steps come from the 500M build of the same mix, with the schedule spanning them;
- scoring is on the same 50M validation split; validation documents are assigned by a seeded hash, so none can appear in the 500M training split;
- the loop counts as the better use of time only if it wins by T, the paper says it costs more than it is worth if it loses by T, and anything between is a tie.

`484732d` added `total_steps` to pretraining for this. `9db4f3c` removed an estimate of "about 2.8 times the steps" from the paper, since the ratio had not been measured.

**13:13–14:50. Deep supervision (`wp-r2b-deep`).** A half-weighted loss on one randomly chosen earlier pass. It reached 4.112, 0.023 behind state norm alone. It led slightly at step 500 (4.862 against 4.886), was level by step 1,000, and was behind at step 1,500 (4.128 against 4.111). It was better at one loop (4.194 against 4.217), which is what supervising earlier passes is for, at the cost of its best, and it trained about 10% slower. Not adopted (`bb8df5e`, 14:51).

**14:21.** A new Figure 1 (`447d564`, renumbered in `3013af3`) plots validation loss minus the no-recurrence model's at each step. The state-normalized looped model starts level, passes the single-pass model at about 29M tokens, and is still pulling away at the end. The paper calls this a reason to expect the lead to hold at 500M, not evidence that it will.

**14:51. Script and binary revision** with the equal-time stage (`1b075a8`).

**14:51–now. Sampled routing (`wp-r2b-sampled`)**: in training, experts drawn by Gumbel top-k with router noise 0.5. At 16:03 it was at step 1,282 of 1,526. Its in-training validation trailed state norm alone at step 1,000 (4.365 against 4.292) and at step 1,200 (4.276 against 4.190). No held-out result yet.

| Round-two variant (one seed, 50M tokens) | `r = 1` | `r = 2` | `r = 4` | `r = 16` | Best | Against state norm alone (4.089) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Control: fixed loops + state norm | 4.563 | 4.331 | 4.205 | 4.494 | 4.205 | worse by 0.116 |
| Top-8, fixed loops + state norm | 4.491 | 4.264 | 4.141 | 4.478 | 4.141 | worse by 0.052 |
| Top-8, state norm | 4.208 | 4.129 | 4.090 | 4.144 | 4.090 | level (+0.001) |
| Soft routing, state norm | 4.251 | 4.175 | 4.139 | 4.191 | 4.139 | worse by 0.050 |
| Plain recipe, fixed 4 loops | 5.007 | 4.431 | 4.221 | 5.013 | 4.221 | worse by 0.132 |
| Plain recipe, fixed 2 loops | 4.388 | 4.128 | 4.312 | 5.947 | 4.128 | worse by 0.039 |
| Deep supervision, state norm | 4.194 | 4.137 | 4.112 | 4.181 | 4.112 | worse by 0.023 |
| State norm, run once | 4.179 | | | | 4.179 | worse by 0.090 |

## 5. Evaluation changes

| When | Change | Why | Commit |
| --- | --- | --- | --- |
| 11-28 12:07 | Eight zero-shot benchmarks by log-likelihood (`acc`, `acc_norm`, greedy match for LAMBADA), pinned dataset revisions | comparability with published small models | `f14f18f` |
| 11-28 16:42 | Held-out loss on the whole 50M validation split, at each `r`, becomes the main measure; one stage after every pretraining run | seven of eight benchmarks were at chance after 50M tokens | `f8fb9fd` |
| 11-28 22:49 | 400 very easy four-choice questions (`evals/quick.jsonl`), scored by likelihood | a set where a 10M model can move: 33–35% against 25% chance for the 50M models | `07e6b89` |
| 11-29 02:24 | Round-two variants get held-out loss at `r` up to 16, and BLiMP and the easy set at `r` = 1, 2, 4 only | the six-`r` sweep of all eight tasks took about 80 minutes per looped model, on tasks at chance | `1e8d1c5` |
| 11-29 04:45 | `--format chat` scores the easy set in the chat template; `--generate N` has the model answer greedily and reports said, stopped, repeated, mean length | a tuned model expects the chat template, and likelihood among four given answers is not what a user gets | `10b7454` |
| 11-29 07:44 | The paper scores the easy set three ways after tuning: plain likelihood, chat likelihood, and the written answer | as above | `89f7b75` |
| 11-29 10:55 | `said_and_stopped`: the answer names the correct choice before any other **and** ends on its own; the headline generated-answer number | in the rehearsal, answers that ran to the limit named the right choice in passing | `c2d0181`, `e1101a3` |

Baselines on the easy set before any of this was used for tuning: the earlier fine-tuned chat models scored 30.5–31.5% by likelihood in the plain layout. On the first 80 questions in chat format, the earlier SFT checkpoint named the right answer once, and 71% of its answers repeated themselves.

## 6. Fine-tuning for quick answers

The premise, from the review and from [next-steps.md](../next-steps.md): tuning teaches a model this size how to answer, not new facts, and the existing chat data has long answers that a token-mean loss lets dominate.

**05:40, `746ea5e`. Short pairs, an answer limit, and row weighting** ([data.md](../data.md#quick-pairs)):
- `quick:wiki`: "What is X?" or "Who was X?", answered by the first sentence of a Simple English Wikipedia article that the 500M mix read. The rules are conservative: 56,245 of 137,962 articles pass, so the configured 120,000 pairs is a ceiling the data does not reach. After the leakage guard, 56,046 pairs remain (12,787 "Who", 43,259 "What").
- `quick:arithmetic`: 30,000 templated sums, differences, and products of small numbers, with 9,807 distinct strings.
- `max_answer_tokens = 128` drops chat rows with long final answers. It drops 82% of smol-smoltalk's kept rows and a third of FABLE's.
- `loss_weighting = "row"`: each row counts the same in a step. The quick pairs are 32.2% of the rows but only 6.4% of the tokens.
- A guard keeps `evals/quick.jsonl` out of the data. It dropped 199 wiki pairs, and it found 33 rows of the general chat mix that ask a benchmark question. They stay in the general mix (disclosed) and are absent from the quick mix.
- The build (`data/prepared-wpq`) took 1,069.4 s: 267,382 training rows, 53.0M tokens, and the same held-out eval file as the general mix.

**From about 05:41 to 10:55. CPU rehearsal on a 50M model** (`c833954`, [sft.md](../sft.md#rehearsal-of-the-quick-question-mix)). Each mix ran 600 steps of 16 rows from `wp-abl-statenorm` on the CPU, with the whitepaper schedule. Then the easy set was scored in chat format, with greedy answers of at most 32 tokens at `r = 4`.

| Mix | Likelihood (`acc`) | Names the right answer first | Stops on its own | Repeats | Mean length |
| --- | ---: | ---: | ---: | ---: | ---: |
| General chat mix, token-weighted | 27.0% | 2.5% | 0.25% (1 of 400) | 74.8% | 31.9 tokens |
| Quick-question mix, row-weighted | 27.8% | 1.5% | 97.0% | 4.0% | 10.4 tokens |

- The quick mix teaches the form in 600 steps: one short sentence that ends ("What is 5 - 2?" gets "The answer is 3."). The general mix's answers run to the limit, and three quarters of them loop.
- Neither model knows the facts. Both are at chance by likelihood. The quick model says "The city of France is a country in the United States." Whether right answers follow needs the 500M models.
- The general model's 2.5% included right numbers buried in rambles, which is why the stricter `said_and_stopped` score was added (10:55).

**07:44–08:07. Two mixes for the 500M models.** The paper (`89f7b75`) and report (`d09684f`) describe both. The pipeline (`f54b096`, installed 08:07) tunes each 500M model twice with the same schedule: 8,000 steps of 16 conversations, learning rate 1e-4 cosine to 1e-5. The quick-question mix runs first, then the general chat mix (128,000 conversations sampled from a 600,620-row split). Each tuned model gets the FABLE held-out eval, the eight benchmarks, and the easy set in plain and chat format with generated answers. The quick mix was designed before either 500M model existed.

## 7. Pipeline script revisions

Bash reads a script while it runs, so `scripts/whitepaper.sh` was never edited in place while the pipeline ran. Each revision was drafted as a staged copy outside the repository, syntax-checked, and for the larger ones dry-run end to end with a stand-in trainer. It was installed by stopping the pipeline and its trainer just after a stage started, copying the file in, and relaunching. A training run lost at most the minute since it started, or resumed from its checkpoint. A new binary went in the same way, with the previous one kept as `target/release/loopmind.prev`. Binaries that changed model code (17:17 and 02:24) were checked first: existing checkpoints scored identically under them. The 06:48 and 11:10 binaries changed only scoring code. The 14:51 binary added a pretraining option that configs without it ignore. Changes to `scripts/whitepaper_select.py` and the report script took effect without a restart, because the shell runs them fresh each time.

| Installed | At the start of | Commit | What changed | Binary |
| --- | --- | --- | --- | --- |
| 11-28 12:26–12:28 | first launch, relaunched once before any stage ran; both waited for CUDA | `f14f18f`, `7e4f072`, `d784d10` | stages 1–7; 21% SFT sample; `r = 8` on the 500M learning curve | first |
| 11-28 16:40 | `wp-noloop` (8-minute pause) | `f8fb9fd` | held-out-loss stages; rule 2 on held-out loss | `val-loss` added |
| 11-28 18:45 | `wp-loop8` | `a41e815` | the four ablations, before the 500M runs when `ablations-first` exists | ablation options, rebuilt in place at 17:17; old checkpoints scored the same under it |
| 11-29 02:24 | `wp-abl-loop2` | `1e8d1c5` | round two: base rule, second no-loop seed, micro-batch probe, variants and twin, factor-by-factor choice, combination run, twin-first 500M runs | variant options |
| 11-29 05:18 | `wp-r2-soft` (stopped) | `45e3e43` | second-seed stage follows the chosen model and its twin | |
| 11-29 05:20 | `wp-r2-base` | `9240997` | base control before the other variants | |
| 11-29 06:48 | `wp-r2b-w8` | `ff008f6` | fixed loops dropped; width retest; variant list re-read after every run | chat-format bench |
| 11-29 08:07 | `wp-r2b-soft` | `f54b096` | SFT on two mixes; easy set in chat format with generated answers | |
| 11-29 10:37 | `wp-statenorm-noloop` | `6f606b1` | state norm run once; the chosen model's twin trained at 50M before the long runs | |
| 11-29 11:10 | `wp-r2b-plain2` | `c2d0181` (binary only) | | `said_and_stopped` |
| 11-29 13:13 | `wp-r2b-deep` (at step 31) | `10e4824` | the 500M baseline is the stronger single-pass model at 50M | |
| 11-29 14:51 | `wp-r2b-sampled` | `1b075a8` | equal-time speed probes and the equal-time baseline run before the 500M runs | pretraining `total_steps` |

Other pipeline-related commits: `6a222c2` (07:22) tests the selection rules against stand-in results (10 tests) and runs them in CI, and `016424f` (09:44) publishes the report's figures into `docs/figures/` for the paper. The pause at about 11:59 and the resume at 12:53 used `scripts/pause_all.sh` and `scripts/resume_all.sh` (`50b512b`, [chapter 3](03-research-and-operations.md)).

## 8. Decision log

The rules as they stand are in [whitepaper.md, Section 4.6](../whitepaper.md#46-decision-rules) and, from round two on, in `scripts/whitepaper_select.py` and `scripts/whitepaper.sh`.

| Rule | Written | Known when written | Revisions, with what was known | Outcome so far |
| --- | --- | --- | --- | --- |
| 1. Learning rate: 6e-4 or 3e-4, lower final validation at `r = 4` | 11-28 12:07 (`f14f18f`) | no run at 6e-4; the 500M design had doubled the rate by a batch-size rule | none | 15:11: 4.207 against 4.666, 6e-4 for every run |
| 2. Loop depth: mean 8 replaces mean 4 only if better by a margin | 11-28 12:07, on benchmark mean, 0.5 points | nothing trained | 11-28 16:42 (`f8fb9fd`): on best held-out loss, 0.02 nats. The first model was at chance on 7 of 8 tasks; the mean-8 model had not started | 20:40: 4.257 against 4.200, mean 4 stays |
| Ablations before the 500M runs | 11-28 17:21 (`62c2078`, marker in `a41e815`) | no-recurrence led, 4.138 against 4.200 | made the default under the standing goal, with a veto window to about 21:00; not vetoed | ran 21:57–03:23 |
| 3 (first). Single best ablation replaces the 500M config if better by 0.02; no combinations | 11-28 17:21 | no ablation trained | **replaced** 11-28 22:38–22:50, after the state-norm run's partial curve had been seen (equal at step 300, ahead by 0.037 at step 700) and that curve prompted the review; the other three ablations had not started | never applied |
| 3. Which ablations carry forward: fixed loops kept unless worse by more than 0.03 (for batching); state norm adopted if better by 0.03 with the lead holding | 11-28 22:38 (`45e814c`), 22:50 (`2098a9a`) | state norm half trained; others not started | the batching reason failed at the 03:52 probe; in effect superseded at 06:48, when the control's result dropped the fixed count for later variants (rule 4, next row) | 03:23: base = fixed loops + state norm, a pair never trained together |
| 4. Round two: `T = max(0.03, 2d)`; 8 experts if lower at all; soft or sampled routing, plain recipe, deep supervision, averaged balance each by T; a lead must hold at steps 1,000 and 1,500 without halving; 2 plain loops unless 4 better by T; an untrained combination gets one more run, kept within 0.01 of the best single | 11-28 22:38 / 22:50 | as above; no round-two run | three additions, none changing a threshold: the **base control** (11-29 05:21, after top-8 finished, before any other variant); **what the control decides** (05:55, written at the control's step ~700, before reading it: drop fixed loops if it is more than 0.01 worse than state norm; keep 8 experts only if top-8 beat the control); the **width refinement** (06:49, after the control scored 4.205 and before any later variant: retest top-8 on the new base and keep 8 experts only if it beats state norm alone) | `d = 0.003`, `T = 0.03`; fixed loops dropped; 2 experts kept (4.090 against 4.089); nothing adopted through deep supervision |
| Second control: the state-norm model run once | 11-29 10:16 (`8d7db18`), pipeline 10:37 | soft routing done; the looped model's lead might belong to the norm | changes no rule; the chosen model's twin is now trained at 50M before the 500M runs | 11:09: 4.179; the lead belongs to the loop |
| 5. Long runs | 11-28 12:07: 500M LoopMind, then no recurrence. 11-28 22:50: the chosen model's twin first, then the looped model | 12:07: nothing trained; 22:50: the review's reasons (rehearse the recipe over a full schedule, a reference curve) | **revised** 11-29 13:12 (`f6fa45f`): the baseline is the stronger at 50M of the twin and the plain no-recurrence model. The twin of the likely choice scored 4.179 against 4.138. Before any 500M run; can only make the comparison harder for the loop | not yet applied; on current numbers the baseline is the plain no-recurrence model |
| 6. Equal training time: the loop is the better use of time only if it beats a time-matched single-pass run by T; loses by T, the paper says so; otherwise a tie | 11-29 13:48 (`80249d8`) | the loop led by 0.049 at equal tokens; nothing known at equal time | `9db4f3c` (13:49) removed an unmeasured step ratio from the paper | 11-29 21:45: baseline 3.507 against 4.089; the loop loses by 0.582 |
| 7. Learning-rate sweep of both 500M candidates at 50M tokens (1.2e-3, 2.4e-3 beside 6e-4; double while best is at the highest rate, up to 9.6e-3); each 500M run uses its own best | 11-29 22:36 | equal-time showed the 50M rate was too low; 500M baseline had run ~50 min at 6e-4 and was stopped | none yet | **done**: baseline best **4.8e-3 → 3.654**; looped best **2.4e-3 → 3.637** |
| 8. Between the sweep and 500M: short horizon rate check on the single-pass model, and a `beta2=0.997` check on each model | 11-29 23:01 | rule 7's first run under way; published work suggests best rate falls with length and that `beta2` 0.95 is low at this batch | none yet | **done**: divisor **1**; both **beta2=0.95**; 500M starting |
| Micro-batch: 2 or 4 sequences per pass only if at least 10% faster | 11-29 02:25 (`1e8d1c5`) | the review's point that the GPU read 23% busy | none | 03:52: batch of 1 |
| Second seeds | 11-28 12:07: the original 50M pair | nothing trained | 11-29 02:25: the no-recurrence seed moved early to set T. 05:18: the stage follows the chosen model and its twin. With rule 5 revised, the baseline's second seed (`wp-noloop-s7`) already exists | the looped model's second seed is still to run |

## 9. State now (2026-11-29, 18:35, paused for a reboot)

**Results at 50M tokens.** One seed each unless noted. Held-out loss is on the full validation split. BLiMP and the easy set are at the `r` with the best loss. The easy set is `acc_norm` with chance at 25%. Speeds from the mean-8 run on are lowered by CPU jobs sharing the machine, and the 2-loop plain run's by a thermal clamp.

| Run | Model | Best held-out loss (`r`) | Loss at `r = 1` | BLiMP | Easy set | Train tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `wp-loop4` | LoopMind as designed, mean 4 | 4.200 (4) | 4.321 | 55.9 | 33.0 | 11,697 |
| `wp-loop8` | loop mean 8 | 4.257 (8) | 4.568 | 55.6 | | 8,085 |
| `wp-noloop` | no recurrence, seed 42 | 4.138 (1) | 4.138 | 56.0 | 34.5 | 25,991 |
| `wp-noloop-s7` | no recurrence, seed 7 | 4.141 (1) | 4.141 | 57.1 | | 31,915 |
| `wp-unshared` | unshared 10 layers, 30.0M params | **3.991** (1) | 3.991 | 56.9 | 33.8 | 10,129 |
| `wp-abl-statenorm` | **state norm** | **4.089** (4) | 4.217 | 57.0 | | 11,300 |
| `wp-abl-fixed4` | fixed 4 loops | 4.165 (4) | 4.869 | 57.4 | | 10,998 |
| `wp-abl-fullbptt` | full backprop, cap 8 | 4.195 (4) | 4.328 | 57.1 | | 11,234 |
| `wp-abl-loop2` | loop mean 2 | 4.188 (2) | 4.221 | not scored at `r = 2` | | 18,612 |
| `wp-statenorm-noloop` | state norm, run once | 4.179 (1) | 4.179 | 56.5 | 32.0 | 31,851 |
| `wp-r2-base` | control: fixed loops + state norm | 4.205 (4) | 4.563 | 55.6 | 32.8 | 11,045 |
| `wp-r2-w8` | top-8, fixed loops + state norm | 4.141 (4) | 4.491 | 58.3 | 35.0 | 11,247 |
| `wp-r2b-w8` | top-8, state norm | 4.090 (4) | 4.208 | 58.9 | 33.0 | 12,406 |
| `wp-r2b-soft` | soft routing, state norm | 4.139 (4) | 4.251 | 57.1 | 32.8 | 15,249 |
| `wp-r2b-plain4` | plain recipe, fixed 4 loops | 4.221 (4) | 5.007 | 55.2 | 33.8 | 11,437 |
| `wp-r2b-plain2` | plain recipe, fixed 2 loops | 4.128 (2) | 4.388 | 56.9 | 34.2 | 17,478 |
| `wp-r2b-deep` | deep supervision, state norm | 4.112 (4) | 4.194 | 57.3 | 34.0 | 10,110 |
| `wp-r2b-sampled` | sampled routing, state norm | 4.176 (4) | 4.264 | 57.4 | 31.2 | 10,656 |
| `wp-r2b-balance` | averaged balance loss, state norm | 4.092 (4) | 4.213 | 57.1 | 31.5 | 11,002 |
| `wp-r2-w8-noloop` | top-8, state norm, run once | 4.161 (1) | 4.161 | 57.7 | 35.0 | |

BLiMP spans 55.2–58.9% and the easy set 32.0–35.0% across these runs. Two seeds of one model differ by 1.1 BLiMP points, so neither ranks the models.

**Decided:**
- learning rate 6e-4;
- loop mean 4, not 8;
- `T = 0.03`;
- one sequence per forward pass;
- no fixed loop count except in the plain recipes;
- two active experts;
- soft routing, sampled routing, the plain recipe, deep supervision, and the averaged balance loss not adopted;
- the 500M baseline is the stronger single-pass model at 50M.

If the remaining variant does not beat 4.089 by 0.03 with its lead holding, the code chooses state norm alone for the long runs. It needs no extra 50M run, since that exact model is `wp-abl-statenorm` and its twin is `wp-statenorm-noloop`. The baseline would then be the plain no-recurrence model (4.138 against 4.179).

**Sampled routing** finished at 16:17 and scored 4.176 at 16:20, behind state norm at steps 1,000 and 1,500 as well. The averaged balance loss finished at 17:55 level with state norm (4.092), so it is not adopted either. The top-8 model run once finished at 18:31 (4.161); it is descriptive and decides nothing. Round two is complete.

**The choice, recorded at 18:31:40** in `runs/whitepaper/choices.env`: `R2_SETTINGS='state_norm=true'`, trained as `wp-abl-statenorm`; the 500M baseline is `wp-noloop` (4.138 against the twin's 4.179). The pipeline was then stopped for a reboot (`scripts/pause_all.sh`, 18:35) and resumed at the equal-time control. See [handoff.md](../../handoff.md).

**Update, 2026-11-30 ~00:00.** Rule 6 finished: equal-time baseline 3.507 against 4.089. That run also showed the 50M learning rate was too low, so rules 7 and 8 were written before further long runs. A 500M baseline start at 6e-4 was stopped and kept (`runs/wp-500m-noloop.stopped-6e-4`); it resumes only if the sweep picks 6e-4. The pipeline is in the rule-7 sweep: single-pass 1.2e-3 → 3.797, 2.4e-3 → 3.666, and 4.8e-3 training; the looped model still has only its 6e-4 point.

**Update, 2026-11-30 ~02:09.** Single-pass sweep finished (best **4.8e-3 → 3.654**). Looped: 6e-4 → 4.089, 1.2e-3 → **3.848** (BLiMP 57.4% at r4); `wp-lr-loop-2.4e-3` is training.

**Update, 2026-11-30 ~03:26.** Looped 2.4e-3 finished: best held-out **3.637 at r4** (r1 3.786, r2 3.667, r4 3.637, r8 3.644, r16 3.648; BLiMP 59.3/60.6/60.9%). Beats prior looped 3.848 (−0.211); 0.017 under single-pass 3.654 (short of the 0.03 lead bar). Pipeline auto-started `wp-lr-loop-4.8e-3`.

**Update, 2026-11-30 ~04:40.** Looped **4.8e-3 → 4.112** at r4 (r1 4.214, r2 4.123, r4 4.112, r8 4.113, r16 4.113) — worse than 3.637 by 0.475; no 9.6e-3. Rule 7 complete: baseline best **4.8e-3**, looped best **2.4e-3**. BLiMP on 4.8e-3, then rule 8.

**Update, 2026-11-30 ~04:44.** Rule 7 BLiMP for looped 4.8e-3: 56.7/57.9/58.2%. Choices recorded (`SWEEP_LOOP_LR=2.4e-3`, `SWEEP_BASE_LR=4.8e-3`). Rule 8 started: **`wp-hz-2.4e-03`** training (short-horizon rate check).

**Update, 2026-11-30 ~04:52.** Short-horizon **2.4e-3 → 4.833** (r1, 12.5M tokens). BLiMP wrapping; next **`wp-hz-4.8e-03`**.

**Update, 2026-11-30 ~05:00.** Short-horizon **4.8e-3 → 4.790** (beats 4.833). Best still at highest rate → **`wp-hz-9.6e-03`** next.

**Update, 2026-11-30 ~05:09.** Short-horizon **9.6e-3 → 4.867** (worse than 4.790). Horizon still runs the last factor (**1.9e-2**); if 4.8e-3 stays best, `LR500_DIVISOR=1`.

**Update, 2026-11-30 ~05:17.** Short-horizon **1.9e-2 → 5.444**. Horizon complete; best factor is 1× → **`LR500_DIVISOR=1`**. Next: `beta2=0.997` checks.

**Update, 2026-11-30 ~05:18.** `LR500_DIVISOR=1` written. **`wp-b2-base`** training (4.8e-3, beta2=0.997, full 50M). Then `wp-b2-loop`.

**Update, 2026-11-30 ~05:50.** **`wp-b2-base` → 3.726** (vs baseline 3.654). Keep **`beta2=0.95`** for baseline. Next: `wp-b2-loop`.

**Update, 2026-11-30 ~05:51.** **`BETA2_BASE=0.95`** written. **`wp-b2-loop`** training (2.4e-3, beta2=0.997). Needs ≤3.617 to adopt 0.997.

**Update, 2026-11-30 ~07:05.** **`wp-b2-loop` → 3.680** at r4 (r1 3.824, r2 3.708, r4 3.680, r8 3.687, r16 3.690). Keep **`beta2=0.95`**. Rule 8 complete after BLiMP; 500M next.

**Update, 2026-11-30 ~07:09.** **`BETA2_LOOP=0.95`** written (BLiMP 59.7/61.1/61.7%). Rule 8 complete. **`wp-500m-noloop` training** (LR 4.8e-3, beta2 0.95, micro-batch 1, ~4.3 h ETA); looped 500M follows at 2.4e-3 / beta2 0.95.

**Update, 2026-11-30 ~11:28.** **`wp-500m-noloop` finished** (15,259 steps, train loss 2.989). Held-out **r1 2.983**. Bench mean **38.2%** (BLiMP **66.8%**); quick **36.5%**.

**Update, 2026-11-30 ~11:31.** Auto-chain confirmed: **`wp-500m-loop` training** (`runs/pretrain-500m`, LR 2.4e-3, beta2 0.95, micro-batch 1, ~11 h ETA).

**Update, 2026-11-30 ~23:02.** **`wp-500m-loop` final held-out**: r1 **3.087**, r2 2.955, **r4 2.912**, r8 2.918, r16 2.926, r32 2.929 (train loss 3.024). Best beats baseline r1 **2.983** by **0.071**. Full benches (`r` = 1..32) running; then curves and SFT.

**Update, 2026-12-01 ~00:17.** **`wp-500m-loop` benches done.** Mean: r1 37.8%, r2 38.6%, **r4 38.7%**, r8 38.5%, r16 38.5%, r32 38.5% (vs baseline **38.2%**). BLiMP: r1 65.6%, r2 68.5%, **r4 69.2%**, r8 69.2%, r16 69.1%, r32 68.9% (vs baseline **66.8%**). Quick: r1 **37.0%**, r2 36.0%, r4 35.2%, r8 33.2%, r16 34.5%, r32 34.2% (vs baseline **36.5%**). Pipeline auto-started learning curves (`curve-loop-1500`); SFT follows.

**Planned order of what remains** (`scripts/whitepaper.sh`):

1. ~~Finish rule 7~~ and ~~rule 8~~ (done 2026-11-30).
2. ~~The 500M baseline (`wp-500m-noloop`)~~ (done: val **2.983**, BLiMP **66.8%**, mean **38.2%**); ~~the 500M looped model (`runs/pretrain-500m`)~~ (done: held-out best **r4 2.912**, mean **38.7%**, BLiMP **69.2%**, quick best **37.0%** at r1).
4. Learning curves from every 6th checkpoint (about 49M tokens apart): benchmarks at `r` = 1, 4, 8 for the looped model and `r = 1` for the baseline — **in progress** (`curve-loop-3000`; 1500 pair done).
5. SFT of both 500M models on the quick-question mix, then on the general chat mix. Each tuned model gets the FABLE eval, the benchmarks, and the easy set in plain and chat format with generated answers.
6. Second seed: the chosen looped model at seed 7 at 50M tokens (`wp-long-s7`). The baseline's second seed already exists if it is the plain no-recurrence model.

**Still open**, as listed in next-steps.md: learning curves and SFT; the looped model's own seed spread; and whether the experts earn their 6.3M parameters, which no planned run tests.
