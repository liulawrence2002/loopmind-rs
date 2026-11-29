# 01. Foundations: from an empty repository to a chat model

*2026-11-26 18:20 to 2026-11-28 10:29 (Eastern). PRs #1 to #9, three commits pushed straight to `main`, and the first four commits of #10.*

In about 40 hours the project went from an empty repository to a complete Rust/Burn pipeline: tokenizer, data builds, pretraining, fine-tuning, held-out evaluation, and a local chat page. It also produced a 9.9M-parameter looped mixture-of-experts model trained on one RTX 4070 Laptop GPU. The best model at the end of the chapter is the fine-tuned model plus one low-learning-rate pass. It writes fluent fragments and gets 20 of 148 checkable held-out questions right (16.1% macro accuracy). Two DPO runs and a larger English fine-tuning mix all scored worse, so none of them was kept.

## How to read this chapter

- Times are local Eastern time (UTC−5), as `git log` shows them. Two commits, `c51a21b` and `eb423e0`, were recorded with UTC timestamps, so git shows them as 00:27 and 00:46 on 2026-11-27. Their Eastern times, used here, are 19:27 and 19:46 on 2026-11-26, a few minutes before their merges.
- Hashes are the commits on `main`. PR #10 was rebase-merged, so its own commit list shows different hashes for the same commits.
- Run outputs under `runs/` are not in git. Numbers quoted from them come from those local logs and eval reports (`runs/*/train.log`, `metrics.jsonl`, `runs/eval/*.md`).
- "Held-out loss" means token-mean masked cross-entropy in nats, so lower is better. `r` is the loop count, the number of passes through the shared core.
- PRs #1 to #6 were written by a cloud coding agent on a VM with no GPU (the `cursor/*` branches), so their timings are CPU timings. From #7 on, the work ran on the 4070 laptop itself (the `claude/*` branches).

## The model in one paragraph

A tied 6,400-token embedding feeds a prelude of one dense transformer layer. Next comes a core of two mixture-of-experts layers that runs `r` times with shared weights, then a coda of one dense layer and the tied output head. Each core layer has 32 SwiGLU experts of width 128. A router picks two of them per token, and it picks again on every pass. A Switch-style balance loss (coefficient 0.01) keeps all experts in use. Each pass computes `s = Core(s) + e`, where `e` is the prelude output, and the loop starts from `s = e`. The model width (`d_model`) is 256, and attention is grouped-query with 4 query heads and 2 key/value heads. Other details: RoPE with θ = 1e6, RMSNorm pre-norm, no biases, and a 1,024-token context. During training, each sequence draws its own `r` from a Poisson distribution with mean 4, clamped to 1 to 16, and backpropagation stops after the last 4 passes. The model has 9,914,624 parameters. Leaving out the embedding and head, 2,377,984 of them are active per token. Every choice is explained in [architecture.md](../architecture.md), which was written later (in chapter 2).

## 2026-11-26, evening: M0 to M4 on a CPU-only machine (#1 to #6)

- **18:20** `6b04aa1`. Initial commit: a one-line README.
- **18:36** `ff64bf1`, #1, **M0 scaffold.** A Cargo workspace with five crates (`loopmind-model`, `loopmind-tokenizer`, `loopmind-data`, `loopmind-train`, and the `loopmind` CLI), plus `configs/default.toml`, a parameter census, MIT/Apache-2.0 dual licensing, and CI. CI runs fmt, clippy with warnings as errors, the tests, and `loopmind params`. Burn 0.22.1 is used only inside `loopmind-model`, so no other crate depends on a tensor framework.
  - **Census.** 9,914,624 total parameters and 2,377,984 active per token. The planning brief had quoted about 9,654,016 and 2,117,376. Those figures fit this embedding and MoE exactly, but they would need a dense SwiGLU width of about 598. The census uses the usual 768 instead: two-thirds of 4 × 256, rounded up to a multiple of 256. So both totals are 260,608 higher than the brief's. A unit test pins the new figures.
  - **Departures from the brief and from the source papers, recorded in the PR:**
    - The block is a Llama/MiniMind-style pre-norm block, bias-free, with no QK-norm. Huginn's four-norm "sandwich" was left out.
    - There is no learned adapter that merges the input back into the loop (Huginn has one). A plain residual add does the job at no parameter cost.
    - Attention is ordinary grouped-query attention, and the experts are SwiGLU. MoEUT also routes attention and uses ReLU experts.
    - RMSNorm ε is 1e-6.
  - **Candle.** Burn 0.22 had dropped its Candle backend, so any Candle comparison would have to link Candle on its own.
- **19:16** `9eb43d5`, #2, **M1 forward pass.** This PR built the prelude, the looped MoE core, and the coda, with top-2 routing, the balance loss, and truncated backprop. `r` is a runtime argument.
  - **Tests.**
    - Output shapes are right, and `r = 1` and `r = 3` give different logits.
    - Truncation does not change forward values.
    - With routes forced to cover every expert, every parameter gets a nonzero gradient.
    - A tiny batch's loss falls over 40 SGD steps.
    - Sampled loop counts stay in range.
  - **PyTorch parity.** `python/reference.py` implements the same recurrence. A CI job compares logits at `r = 1` and `r = 3` on `configs/tiny.toml`. The largest gap was 8.345e-7 against a 1e-5 gate, and the aux loss matched exactly.
  - **Burn vs Candle.** One MoE layer, forward plus backward, on CPU: Burn's median step was 29.80 ms and Candle's was 38.60 ms. Burn was about 1.3× faster and already ran the model, so the project stayed on Burn ([framework-decision.md](../framework-decision.md)). There was no GPU on the VM. The doc says to reopen the question only if a CUDA profile of a full training step favors Candle. No CUDA timing was recorded in this chapter.
  - **One sequence at a time.** The forward runs each sequence on its own, so that `r` and the truncation window really are per sequence. That choice is what later forced `micro_batch = 1`.
  - **CI fix.** The second commit in the PR fixed CI. The parity export test was filtered with `--exact` and a prefix, so no test ran, and the PyTorch job had nothing to compare.
- **19:27** `c51a21b` (merged at 19:48 as `b889d71`), #3, **M2 tokenizer** ([tokenizer.md](../tokenizer.md)). A byte-level BPE with exactly 6,400 tokens, trained with the `tokenizers` crate on about 202 MB of text. The text was in proportion to the pretraining mix, plus FABLE code, SQL, JSON, dialogue, and tool rows.
  - Nine special tokens each get one id, and the role names are tokens of their own.
  - The chat template returns ids plus a mask that supervises assistant content, the `<|im_end|>` that closes it, and a final `<|eos|>`.
  - There is no unicode normalizer, so encoding then decoding gives back exactly the input bytes.
  - The corpus is the leading slice of each stream at a pinned revision, not a shuffled draw.
  - On all nine held-out slices it packs more bytes into each token than MiniMind2's tokenizer, which also has 6,400 tokens. Examples: FineWeb-Edu 3.790 vs 3.309, TinyStories 3.688 vs 2.961, SQL 3.170 vs 2.114, JSON 2.677 vs 2.210. MiniMind's vocabulary also covers Chinese.
- **19:46** `eb423e0` (merged at 19:50 as `30cf4b5`), #4, **M3 data pipeline** ([data.md](../data.md)). It was stacked on #3.
  - **Pretraining mix.** 50% FineWeb-Edu (sample-10BT), 20% Cosmopedia-v2, 20% TinyStories, and 10% English Wikipedia text from FABLE. Documents are separated by `<|eos|>` and packed into 1,024-token `u16` shards. Each source stops at a multiple of 1,024 tokens, so the "50M" mix is 49,997,824 train tokens (48,826 sequences). Validation is an extra ~1% of each source (497,664 tokens). The build took 44.6 s.
  - **SFT split.** The English rows of ten FABLE chat configs, rendered with the M2 template, with conversations over 1,024 tokens dropped. Of 200,000 rows seen, 153,517 were kept for training, 27,413 were dropped as non-English, and 17,070 as too long. The build took 82.3 s.
  - **Eval holdout.** 2,000 checkable rows are held out in `eval.jsonl`: 500 each of math, logic, science, and JSON. CC-BY-SA rows are kept unless a flag excludes them.
  - Both builds have pinned revisions and a fingerprint, and they resume after an interruption.
- **No #5.** Number 5 does not resolve to a PR or an issue on GitHub.
- **21:59** `938b265`, #6, **M4 pretraining loop** ([pretrain.md](../pretrain.md)).
  - **Optimizer.** AdamW with 100 warmup steps, then a cosine from 3e-4 to 3e-5. Gradients are clipped to a global L2 norm of 1.0. Weight decay is 0.1, and it skips the embedding and the RMSNorm scales.
  - **Batch.** `micro_batch = 1` and 8,192 tokens per step (8 sequences of 1,024), so one epoch is 6,104 steps.
  - **Checkpoints.** A checkpoint stores the model, the AdamW state, the data cursor, and the loop RNG, and `--resume` continues from it. `loopmind sample` gives greedy continuations.
  - **CPU smoke run.** 199 steps took loss from 8.997 to 6.334 at a median 308 tok/s (ln 6400 = 8.76). Then the OS killed the process for using about 15 GB. The cause was a tape leak: the accumulated gradients kept every microbatch's autograd graph alive. Gradients are now detached before accumulation, and a 12-step rerun stayed at 4.0–4.7 GB. The step-200 validation never printed. #7 later found a separate memory problem in validation, which probably caused that too.
  - **Precision.** On CUDA the plan was to probe bf16, then f16, then f32, and store the weights in the first dtype that gave finite values, with no f32 master copy. The VM never ran that probe.
  - **GPU estimate.** 5,000–12,000 tok/s on the 4070, or 1–3 hours per epoch.

## 2026-11-26, night: the first GPU runs (#7, #8)

From here the work ran on the RTX 4070 Laptop (8 GB, driver 550, CUDA 12.5 toolkit). The owner asked for a review of the repository and for training to start.

- **22:17–22:27** **Setup and a bf16 probe.** A CUDA release build, then a rebuild of the 50M pretraining data on the laptop, which reproduced M3 exactly (49,997,824 tokens, 101,035,087 bytes). A short benchmark on synthetic shards with the default `"auto"` precision picked bf16. Its first microbatch loss was not finite.
- **22:28** **First f32 run, lost.** It ran out of device memory in the step-200 validation. Validation ran before the step-200 checkpoint was written, so all 200 steps were lost (`runs/failed/pretrain-oom-step200`). The cause: validation ran the untruncated `r = 8` forward on the autodiff device, which kept all eight passes' activations, twice what a training step holds.
- **22:35** **Relaunched.** Validation and greedy sampling now run on the model's non-autodiff copy (`Module::valid()`).
  - Step-200 validation: r1 6.415, r2 6.411, r4 6.411, r8 6.414.
  - Speed: about 4,100 tok/s, with memory flat at 7.4 GB and the GPU about 40% busy. That is about 3.5 hours per epoch.
  - The loss tracked the CPU smoke run (7.146 vs 7.140 at step 100), and two launches with the same seed logged identical losses.
- **23:10** `64f9eee`, **#7** (opened at 23:11). f32 became the default (`precision = "f32"`), and `"auto"` stayed as an opt-in.
  - **Why f32.** Burn's AdamW updates the stored tensors in place, with no f32 master copy. Near 1.0, half a bf16 ulp is about 0.004, and an AdamW step is about the learning rate, at most 3e-4. So the RMSNorm gains could never move, and weight decay would round away.
  - **Cost.** f32 weights plus AdamW state are about 160 MB.
  - **Memory.** Validating every step now peaks at 5.6 GB.
- **23:18** **Fused experts, live.** The run was stopped at step 1,600 and resumed with a fused-expert binary.
  - **Equivalence.** Step 1,601 gave loss 5.0310 and grad norm 1.039; the old binary had given 5.0308 and 1.038.
  - **Speed.** About 12,000 tok/s, against about 4,100. GPU use rose to 75–85%, and MFU from about 0.85% to about 2.3%.
- **23:31** `e5d4c3d`, **#8** (opened at 23:31, stacked on #7). Four changes:
  - **Fused experts.** Each core layer had run 32 separate `[1024, 256] × [256, 128]` SwiGLUs, which is 96 small matmuls per pass. Now the expert weights are concatenated into one `[256, 4096]` gate, one `[256, 4096]` up, and one `[4096, 256]` down, and the router gates are repeated across each expert's columns. That makes three matmuls in place of 96.
    - The concat happens once per forward and every loop pass reuses it.
    - Gradients flow back into each expert's own `Linear`, so the checkpoint layout did not change.
    - The RoPE tables and causal mask are built once per forward. Host reads of slot fractions, the gradient norm, and the loss now take one sync each.
    - A test matches outputs and every expert gradient to the old loop within 1e-5, and PyTorch parity is 9.5e-7.
  - **The bf16 cause.** Three f32 helper tensors met bf16 activations: the RoPE tables, the one-hot of routed expert ids, and the slot fractions in the balance loss. Burn's CPU backend panics on that mix, and CUDA read garbage. All three are now cast, with a regression test. With the fix, `"auto"` trains on the 4070 (step 1: 9.0078 vs 9.0171 in f32, peak memory 1.2 GB). f32 stayed the default because the missing master copy still rounds updates away.
  - **Checkpoint before validation.** A failed validation can no longer cost that step's checkpoint.
  - **M5: `loopmind sft` and `loopmind chat`**, described in the next section.
- **Shortly after midnight** **Second memory crash.** The run ran out of device memory at step 5,701 on an ordinary training step. The passes before the backprop window were detached, but autodiff still held their activations until backward, so memory grew with the sampled `r`. A synthetic run at loop mean 14 failed on its first step, and the live run sat at about 7.6 GB, so one rare long draw was enough.
- **00:12** `1363ae6` (in #8). Those early passes now run on the non-autodiff copy, and their result is lifted back as a constant. They never received gradients, so values and gradients are unchanged.
  - Peak memory fell to 4.4 GB at loop mean 14 and on the live run. At loop mean 2 it stayed at 3.3 GB.
  - Resumed at 00:10 from the step-5,600 checkpoint, steps 5,601–5,604 reproduced the crashed run's loss, grad norm, and loop counts to four decimals.
- **About 00:16** **Pretraining finished:** 6,104 steps, 49,998,848 tokens, and a final training loss of 4.13.

Pretraining validation, on 16 held-out sequences (`runs/pretrain/metrics.jsonl`). There was no validation at the final step, 6,104.

| Step | r = 1 | r = 2 | r = 4 | r = 8 |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 6.415 | 6.411 | 6.411 | 6.414 |
| 1,400 | 5.036 | 4.986 | 4.976 | 4.992 |
| 3,200 | 4.545 | 4.455 | 4.433 | 4.458 |
| 5,000 | 4.365 | 4.263 | 4.245 | 4.281 |
| 6,000 | 4.333 | 4.228 | **4.211** | 4.249 |

- Extra passes helped up to the training mean: at the end, r = 4 was 0.12 nats below r = 1. r = 8 gave a little of that back.
- Greedy samples continued TinyStories prompts fluently and fell into loops on factual prompts.
- Nothing yet compared this with a same-size model that has no loop.

## 2026-11-27, overnight: supervised fine-tuning (M5)

The owner asked for SFT to run overnight once pretraining and the expert fusion were done.

- **00:21** **SFT started** from the final pretrain checkpoint. The SFT log shows step 6,104 being loaded. [sft.md](../sft.md) and #8 say step 6,000 instead, which is the last step that had a validation. It ran under a local supervisor script that would resume it up to five times (it never needed to). The recipe ([sft.md](../sft.md)):
  - **Rows.** 16 rows per step. Each row runs alone with its own sampled `r`, padded to a multiple of 64.
  - **Loss.** A step's loss is the token-mean masked NLL over every supervised target in its rows, plus the row-mean balance loss. Long answers weigh more than short ones.
  - **Schedule.** Learning rate 1e-4 to 1e-5 with 100 warmup steps and weight decay 0.1. The optimizer starts fresh. Two epochs come to 19,190 steps.
  - **Validation.** Masked loss on the first 128 rows of `eval.jsonl`, at r = 1, 2, 4, 8. These rows later turned out to be all math (see 2026-11-28).
- **00:22** `71743bb` **Pad to a multiple of 64, not 16.** Probes of 30–40 steps ran at 0.62 s/step with 64 (16 distinct widths) and 0.86 s/step with 16 (63 widths). Each new width costs CubeCL compiles and an autotune pass, which outweighed the extra padding (9.6% of tokens against 2.3%). CubeCL's memory pool took about 7.4 GB in the first steps and then held flat. A stress run at loop mean 14 peaked at 7.84 GB and finished.
- **03:53** **SFT finished.** It took 3 h 32 min in one attempt, averaging 9,050 padded tok/s (MFU 1.7%) with a mean sampled `r` of 4.02. It covered 111.9M padded tokens and 45.5M supervised targets.
- **03:56** `616ff59` recorded the run in [sft.md](../sft.md).

| Step | Epoch | r = 1 | r = 2 | r = 4 | r = 8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 1 | 3.340 | 3.219 | 3.231 | 3.337 |
| 5,000 | 1 | 2.137 | 1.987 | 1.956 | 2.051 |
| 9,500 | 1 | 1.867 | 1.729 | 1.696 | 1.771 |
| 19,190 | 2 | 1.714 | 1.587 | **1.556** | 1.608 |

- r = 4 was best from step 2,000 on. r = 8 trailed at every point, because only 5.1% of training rows drew 8 or more passes.
- The second epoch took r = 4 from 1.696 to 1.556, and the loss was still falling at the end.
- **Samples.** Greedy samples learned the answer format ("Final answer:") but got the arithmetic wrong, and three of four fell into a loop that repeats one phrase. That is why `chat` defaults to sampling with a repetition penalty of 1.1.

## 2026-11-27, early morning: held-out eval, the loop dial, refinement, and DPO (#9)

The owner asked for evaluation and refinement to start on their own after SFT. Offered three options, the owner chose all three: tune the loop dial, run an extra low-learning-rate SFT pass, and try self-generated DPO. The README calls this milestone M6.

- **00:45** `59e4e31`, **#9** (opened at 00:45, stacked on #8). Details are in [refine.md](../refine.md).
  - **`loopmind eval`.** It runs four parts:
    - masked loss over all 2,000 eval rows at r = 1, 2, 4, 8, 16;
    - greedy answers to the first 50 rows of each config at each `r`;
    - two sampled presets (`t0.3-k20`, `t0.7-k40`) at the best `r`;
    - six chat "smoke" prompts.
  - **Scoring.** Math compares the final number, logic the `Answer:` line, science the option letter, and JSON the parsed value. Of the 200 answered rows, 148 can be scored: 50 math, 30 logic, 24 science, 44 JSON. Every reference scores as correct, or as unscored, against itself.
  - **Generation.** There is no KV cache. Prompts of equal length share a batch, and the head runs only at the last position.
  - **`loopmind dpo-pairs`.** The chosen answer is the dataset's reference answer, and the rejected one is the model's own `t0.7-k40` sample.
  - **`loopmind dpo`.** The DPO loss against a frozen copy of the starting weights, with one sampled `r` shared by both rows and the reference, plus an NLL term on the chosen answer with weight 0.2. Other settings: β 0.1, learning rate 1e-5, 8 pairs per step, and 2 epochs over 3,840 pairs, with 256 held out.
  - **`scripts/refine.sh` keep rules.**
    - The refinement pass is kept if held-out loss at the tuned `r` is lower.
    - DPO is kept only if macro accuracy rises by at least 0.5 points and held-out loss rises by at most 0.05.
    - The winner goes into `runs/best.json`, which `chat` uses by default. A rehearsal with a stub binary exercised both rules.
- **03:54–08:38** **The pipeline ran on its own** when SFT ended. It took 4 h 42 min, with no failed stages.

| Stage | Start | Time |
| --- | ---: | ---: |
| eval of `runs/sft` (full sweep) | 03:54 | 1 h 31 min |
| refinement pass, 9,595 steps at 2e-5 to 2e-6 | 05:26 | 1 h 46 min |
| eval of `runs/sft-refine` | 07:12 | 18 min |
| DPO pairs (4,096 from 100,279 candidates) | 07:30 | 43 min |
| DPO, 960 steps | 08:12 | 9 min |
| eval of `runs/dpo` | 08:21 | 15 min |

The loop dial on the SFT model. Loss is over all 2,000 rows, and answers are greedy on the 148 scored rows.

| r | Held-out loss | Greedy macro | Correct | Answer time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.158 | 12.0% | 14 | 162 s |
| 2 | 1.057 | 10.2% | 11 | 263 s |
| 4 | **1.037** | 12.7% | 16 | 502 s |
| 8 | 1.083 | **13.0%** | 16 | 896 s |
| 16 | 1.356 | 12.1% | 13 | 1,689 s |

- Loss was lowest at r = 4. At r = 16 it was worse than at r = 1, so passes beyond the trained depths did not help.
- r = 8 won the recommendation, 13.0% against 12.7%, but both settings got 16 answers right, so the choice is noise. r = 4 had 0.046 lower loss and answered in 56% of the time.
- Greedy beat both sampled presets at r = 8 (11.9% and 9.8%).

The checkpoints, at r = 8 greedy:

| Checkpoint | Loss, r = 4 | Loss, r = 8 | Macro | Correct | Math | Logic | Science | JSON exact | JSON valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | 1.037 | 1.083 | 13.0% | 16 | 2/50 | 1/30 | 8/24 | 5/44 | 82% |
| SFT + refinement pass | **1.008** | **1.051** | **16.1%** | **20** | 1/50 | 2/30 | 9/24 | 8/44 | 82% |
| DPO from the refinement pass | 1.129 | 1.203 | 9.7% | 10 | 1/50 | 1/30 | 8/24 | 0/44 | 78% |

- **Refinement pass: kept.** It lowered held-out loss at every `r`, by 0.029 to 0.044 nats. `runs/best.json` points `chat` at it, at r = 8 greedy.
- **DPO: discarded.** Held-out loss rose 0.15 nats, and exact JSON fell to 0 of 44.
  - The held-out pairs were easy: preference accuracy was 0.82 by step 100 and ended at 0.84.
  - The loss went down by lowering the probability of both answers, the model's own samples faster than the references. A chosen reward of about −0.8 at β 0.1 is about 8 nats less per reference answer.
  - The 0.2 NLL anchor did not hold the chosen answers in place. This is a known DPO failure, falling likelihood of the chosen answer; [refine.md](../refine.md) has the references.
- **What the scores mean.** Math (1–2 of 50) and logic (1–2 of 30) are near zero for every checkpoint, and science (8–9 of 24) is little above guessing. JSON extraction was the only task with a real signal.

The rest of the morning's commits:

- **08:41** `b6e9af3`: the eval report sorted its loss rows as strings, so r = 16 came second. Fixed, with a test. `0d9f763` wrote the run into [refine.md](../refine.md), and `66178ae` merged the SFT branch into the refine branch.
- **08:57–08:58** The owner merged #7, #8, and #9 into `main` (merge commits `57e4077`, `84052ae`, `fe51596`). #8 reported 51 passing tests and #9 reported 62.

## 2026-11-27, morning: a DPO retry, a local chat page, and a diagnosis

- **About 08:55** **Anchored DPO retry**, at the owner's request. `configs/dpo-anchored.toml` started from the refinement pass on the same pairs. It raised `nll_weight` to 1.0 and ran one epoch at 16 pairs per step, which is 240 steps instead of 960. It ran by hand in 4.5 minutes, plus 16 minutes of eval, and was judged by the same keep rule.
  - **The drift shrank.** The mean chosen reward was −0.34 instead of −0.77, and the loss rise was a third of the first run's.
  - **Discarded.** Held-out loss at r = 8 still rose 0.051 (1.102 against 1.051), just over the 0.05 limit, and macro accuracy fell from 16.1% to 11.6%.
  - **Per task.** Math rose from 1 to 5 of 50, while JSON fell from 8 to 2 of 44 and science from 9 to 6 of 24. With 148 scored rows, each of these swings is only a few answers.
  - **09:20** `c428d8e` recorded the retry.
- **09:20** `1e52b67` **`loopmind serve`**, a local chat page that streams from the model. The owner had asked for a chatbot that runs on the project's own inference code.
  - **Server.** Standard library only: a `TcpListener`, one thread per connection, and one worker thread that owns the tokenizer and the loaded checkpoint. Answers stream as NDJSON, and a browser disconnect stops generation.
  - **Page.** It picks the checkpoint, `r`, sampling, seed, and system message, and shows each checkpoint's eval numbers.
  - **Access.** It listens on 127.0.0.1 and refuses requests whose `Host` is not a local name.
  - **Speed.** About 24–35 tokens/s at r = 4 or 8, with no KV cache.
  - **Earlier turns.** Sending earlier turns is off by default, because with an earlier exchange in context the model tended to copy its previous answer.
- **09:25** `0b7d0f3` corrected the docs and the page. SFT is *mostly* single-turn: 4.7% of the train rows are multi-turn dialogue.
- **No PR for these three.** These three commits reached `main` directly, without a PR. Their branch had been created tracking `main`, so a push landed there. CI passed. The upstream was then unset, and later branches were created without tracking.
- **About 09:25** **Diagnosis of wrong answers.** The owner tried the page, saw wrong answers, and asked whether training or post-training needed to change.
  - **Probe.** The pretrained base model, before any chat tuning, was given plain text to continue. "The capital of France is" continued as "the first of the first year…". The few-shot prompt "2 + 3 = 5. 4 + 1 = 5. 6 + 2 =" produced garbage.
  - **Conclusion.** No bug was found: every loss curve behaved normally. The limit was the base model: 9.9M parameters and 50M tokens, about 5 tokens per parameter, with loss still falling when the schedule ended. Fine-tuning teaches the format; it cannot add facts the base never learned.
  - **Recommendations.** Pick targets a model this size can learn. Pretrain much longer (500M tokens is about 12 hours at 12,000 tok/s). Generate arithmetic data. Trim SFT to short answers. Hold off on DPO. The longer pretraining run came back in chapter 2.

## 2026-11-27, late morning: a larger English fine-tuning mix

The owner chose to widen the SFT data first. The first request was to add MiniMind's SFT data, used with the looped architecture as it was. The second was a supplementary dataset from Hugging Face, with English answers only.

- **09:42** `8aae45f` **MiniMind's English rows.** The build now reads `sft_t2t_mini.jsonl` from MiniMind's dataset on Hugging Face, pinned by revision.
  - **Language.** Of its 905,718 rows, 803,183 contain CJK text and were dropped. 31,753 of those have English messages but Chinese tool definitions. 102,126 English rows were kept (22.8M tokens), and the train split grew from 153,517 to 255,643 rows.
  - **Format.** Rows are converted to FABLE's form. Tools go into the system turn, calls into `<tool_call>` tags, and results into `<tool_response>` tags. `reasoning_content` is dropped.
  - **Eval file unchanged.** `eval.jsonl` is byte-identical to the FABLE-only build.
  - **License.** The dataset card lists both Apache-2.0 and CC-BY-NC-2.0 without saying which rows carry which, so any build that includes these rows is treated as non-commercial. Chapter 2's paper data leaves them out.
- **10:54** `e546f54` **smol-smoltalk, an English-answer check, eval-overlap drops, and trimming.**
  - **smol-smoltalk.** Apache-2.0, 460,341 rows. It is the SFT mix used for SmolLM2-135M and 360M, the closest public match to a model this size.
  - **English check.** `language_of` in `python/stream_corpus.py` now judges every source by its answers. It drops answers that are over 30% CJK or over 30% other non-Latin script, answers of 15 or more words that are mostly Romance or Germanic function words, and conversations that are over 2% CJK.
  - **Two stricter versions came first and were rejected.** They dropped 1,064 and 611 FABLE rows whose answers were English (mostly JSON, name lists, and quoted names), and they changed the eval set. The final version drops 162 FABLE rows, none of them eval rows, and `eval.jsonl` stays byte-identical.
  - **Eval overlap.** A MiniMind or smol-smoltalk row whose user prompt matches a prompt from FABLE's four checkable configs (about 60,000 prompts) is dropped: 5,800 rows.
  - **Trimming.** Long MiniMind and smol-smoltalk chats lose whole trailing turns until they fit, instead of being dropped (220,971 rows trimmed).
  - **Build and config.** The build took 960.7 s. `configs/sft-mix.toml` runs the same recipe for one epoch from the pretrain checkpoint, into `runs/sft-mix`, so the earlier runs stay untouched. All 68 tests passed.

| Train split | Rows | Tokens | Share of tokens |
| --- | ---: | ---: | ---: |
| FABLE | 153,396 | 51.0M | 15.1% |
| MiniMind, English | 99,265 | 22.1M | 6.8% |
| smol-smoltalk | 447,224 | 276.0M | 78.1% |
| Total | 699,885 | 349.1M | |

One epoch is 43,743 steps of 16 rows. The English-mix run started at **10:51**, just before the commit.

## 2026-11-27 to 2026-11-28: the English-mix run

- **Timeline.** Training took 11 h 54 min in two sittings. It was paused at checkpoint 25,500 at 16:38.
  - The first resume, at 18:02, failed with `CUDA_ERROR_UNKNOWN`. The laptop had been suspended, and CUDA stayed broken afterward.
  - A reboot fixed it, and the run resumed at 21:20 from checkpoint 25,500, with no steps lost.
  - It finished at 03:26 on 2026-11-28, and its eval ran until 04:16.
- **Throughput.** 43,743 steps at 8,480 padded tok/s (MFU 1.8%), with a mean `r` of 4.01. It covered 371.0M padded tokens and 255.0M supervised targets.
- **In-training validation.** At the end r = 4 was 1.530 on the 128 validation rows, below `runs/sft` (1.556) and just above `runs/sft-refine` (1.520). While the run was going, this was reported as progress.
- **The full eval said otherwise.** It covers all 2,000 rows, 500 per config:

| | `runs/sft` | `runs/sft-refine` | `runs/sft-mix` |
| --- | ---: | ---: | ---: |
| Loss, r = 4 | 1.037 | **1.008** | 1.174 |
| Loss, r = 8 | 1.083 | **1.051** | 1.232 |
| Macro accuracy, r = 8 greedy | 13.0% | **16.1%** | 11.0% |
| Math | 2/50 | 1/50 | 2/50 |
| Logic | 1/30 | 2/30 | 2/30 |
| Science | 8/24 | 9/24 | 8/24 |
| JSON exact | 5/44 | **8/44** | 0/44 |
| JSON valid | 82% | 82% | 58% |

- **Loss.** It was higher at every `r`.
- **JSON.** JSON fell the most. FABLE was now 15% of the tokens, and smol-smoltalk answers in prose. Asked for a JSON object, the model wrote a sentence about writing one.
- **Gains.** Some general knowledge appeared. Asked for the capital of France, it now said Paris, where `runs/sft-refine` answered "The capital of France is the capital of France." Greedy answers still looped, and arithmetic was still wrong ("12 + 7 = 12").
- **The loop dial again.** Answers at r = 8 beat r = 4 (11.0% against 8.4%), while loss was lowest at r = 4, the same pattern as the earlier runs.
- **10:20** (2026-11-28) `a86ea60` recorded the run in [sft.md](../sft.md). It was **kept out of `runs/best.json`**.
  - The commit states the keep rule: macro accuracy at r = 8 greedy of at least 16.1%. The repository had not stated a keep rule for this run before it ran.
  - The checkpoint stays in `runs/sft-mix` and can be chosen on the chat page.
  - A follow-up was proposed but not run: a short low-learning-rate FABLE-only pass from the mix model, to win back the JSON format.

## 2026-11-28, morning: the validation fix, and the turn to a whitepaper

- **10:29** `a3c4358` **SFT validation rows taken round-robin across eval configs.** `eval.jsonl` is grouped by config, so the first 128 rows that SFT validated on were all `math_reasoning`.
  - A limited read now takes rows round-robin across the four configs (32 each for 128), and the end-of-run samples take one prompt per config.
  - Reading every row, as `loopmind eval` does, keeps the file order.
  - **Consequence.** Every in-training SFT curve in this chapter, for `runs/sft`, `runs/sft-refine`, and `runs/sft-mix`, measures math only. The full eval is the comparable measure.
- **The new goal.** With that request the owner also changed the goal. The aim was now a small general model that answers short questions at the 10M scale, accurate enough to support a whitepaper on the architecture. The next request was a design for a 500M-token pretraining run, built but not started.

The next chapter, [02-whitepaper-program.md](02-whitepaper-program.md), continues from `b7a0fc5` (10:59, the 500M-token design) and `f14f18f` (12:07, the whitepaper pipeline).

## Decisions made in this chapter

| Decision | When | Why | Measured here? |
| --- | --- | --- | --- |
| Rust on Burn, not Candle | #2 | Burn ran one MoE layer ~1.3× faster on CPU and already ran the model | CPU only; no CUDA timing |
| Dense width 768, not the brief's implied ~598 | #1 | the usual SwiGLU width; 598 is not a clean width | no |
| Pre-norm Llama/MiniMind block, no QK-norm, no biases | #1 | simplest standard block | no |
| Re-inject the input by addition, no learned adapter | #1, #2 | no extra parameters | no (chapter 2 revisits the loop's state handling) |
| GQA attention and SwiGLU experts, not full MoEUT | #1 | the brief's choice; MoEUT also routes attention and uses ReLU experts | no |
| Top-2 of 32 experts, rerouted every pass | #2 | fine-grained sparse experts in a shared core | no |
| Poisson(4) loop count per sequence, max 16, backprop through the last 4 passes | #2, #6 | a loop dial at inference, with memory capped on 8 GB | memory measured (#8) |
| One sequence per microbatch, 8 per step | #2, #6 | each sequence needs its own `r` | chapter 2's runs use 32 per step |
| 6,400-token English byte-level BPE, role tokens, no normalizer | #3 | small embedding, exact round trip | bytes per token vs MiniMind2's tokenizer |
| f32 weights by default | #7, #8 | no master copy in bf16, so small updates round away | bf16 failure and fix measured |
| Validation and early loop passes run without autodiff | #7, `1363ae6` | two out-of-memory crashes | 5.6 GB and 4.4 GB peaks |
| Checkpoint before validation | #8 | the first GPU run lost 200 steps | |
| Fused expert matmuls | #8 | the GPU sat at ~40% on launch overhead | ~4,100 to ~12,000 tok/s |
| SFT rows padded to a multiple of 64 | `71743bb` | fewer distinct widths, fewer CubeCL compiles | 0.62 vs 0.86 s/step |
| Keep rules decided before the refine pipeline ran | #9 | so the pipeline could choose without a person | both rules fired as intended |
| Generation without a KV cache | #9, `1e52b67` | simpler for a looped model; fast enough at 10M | 24–35 tok/s |
| English answers only, judged by answer text | `e546f54` | owner's requirement; keep the eval set unchanged | eval file byte-identical |
| Trim long chats by whole turns instead of dropping them | `e546f54` | smol-smoltalk's long chats | 220,971 rows trimmed |
| MiniMind rows treated as non-commercial | `8aae45f` | the dataset card lists CC-BY-NC-2.0 | |

## Tried and dropped

| What | Result | Status |
| --- | --- | --- |
| Pure bf16 weights (`precision = "auto"`) | non-finite first loss; after the dtype fix it trains, but updates still round away | f32 default; `"auto"` kept as an opt-in |
| First 4070 pretraining run | out of memory in the step-200 validation; all 200 steps lost | relaunched after the fix |
| CPU smoke run (#6) | killed at ~15 GB by a tape leak after 199 steps | fixed |
| Two stricter English checks | dropped 1,064 and 611 FABLE rows with English answers, and changed the eval set | replaced by the final check |
| DPO, `nll_weight` 0.2, 960 steps | loss +0.15 nats at r = 8, macro 9.7%, JSON exact 0/44 | discarded by the keep rule |
| DPO retry, `nll_weight` 1.0, 240 steps | loss +0.051 at r = 8, macro 11.6% | discarded by the keep rule |
| English-mix SFT (`runs/sft-mix`) | loss 1.232 at r = 8, macro 11.0%, JSON exact 0/44 | not adopted; kept on disk |
| The in-training SFT validation set | the first 128 eval rows were all math | replaced by round-robin rows |

## State at the end of this chapter

**Models** (all under `runs/`, local; every row below shares the same 9.9M-parameter architecture):

| Run | What it is | Best held-out loss | r = 8 greedy macro |
| --- | --- | ---: | ---: |
| `runs/pretrain` | 50M tokens, one epoch, 6,104 steps | 4.211 at r = 4 (16 val sequences, step 6,000) | |
| `runs/sft` | 2 epochs of FABLE English chat | 1.037 at r = 4 | 13.0% |
| `runs/sft-refine` | `runs/sft` + one epoch at 2e-5 | **1.008 at r = 4** | **16.1%** |
| `runs/dpo` | self-generated DPO from `runs/sft-refine` | 1.129 at r = 4 | 9.7% |
| `runs/dpo-anchored` | DPO retry, stronger anchor | 1.051 at r = 4 | 11.6% |
| `runs/sft-mix` | 1 epoch of FABLE + MiniMind + smol-smoltalk | 1.174 at r = 4 | 11.0% |

`runs/best.json` points at `runs/sft-refine`, at r = 8 greedy. The SFT-stage losses are over the 2,000 held-out rows. The pretrain loss is next-token loss on pretraining text, so it is not comparable with them.

**Code.** The repository could build the tokenizer, both datasets, pretrain, fine-tune, evaluate, refine with keep rules, generate DPO pairs, chat on the command line, and serve a local chat page. CI covered fmt, clippy, the tests, and PyTorch parity.

**What was known.**

- **Hardware.** The model trains on an 8 GB laptop GPU in f32 at about 12,000 tok/s. Peak memory is about 4.4 GB, even when training at loop mean 14.
- **The loop dial.** Loss is lowest at r = 4, the training mean, in pretraining, SFT, and the eval. r = 8 is slightly worse, and r = 16 is worse than r = 1. Accuracy barely moves with `r`.
- **Capability.** Answers are format without substance: math and logic are near zero, science is near guessing, and only JSON extraction shows a signal. The base model lacks basic facts and arithmetic, which post-training cannot add.
- **DPO** on self-generated pairs hurt this model in both forms tried.
- **More general chat data** traded JSON skill for some general knowledge and lost on the eval overall.

**What was open.**

- **No baseline.** No same-size model without the loop had been trained, so whether the loop helps was untested.
- **Short pretraining.** It covered 50M tokens (about 5 per parameter), and the loss was still falling.
- **Untested choices.** The loop mean, the 4-pass backprop window, and the input-addition rule were taken from the design, not tested.
- **Batch size.** Training still ran one sequence at a time, at 8 sequences per step.
- **A flaky test.** `resume_matches_an_uninterrupted_step` failed about one full-suite run in three to five, and passed when run alone. It was noticed on 2026-11-27 and left unfixed in this chapter.
- **Proposed, not done.** A FABLE-only pass to win back JSON after the mix run.
