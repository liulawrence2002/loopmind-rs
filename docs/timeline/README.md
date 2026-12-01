# Timeline

A history of the LoopMind project, from an empty repository on 2026-11-26 to the whitepaper program now under way. It records what was done, when, why, and what came of it, including what failed, what was withdrawn, and every change to a rule after it was written.

## Chapters

| Chapter | Period | What it covers |
| --- | --- | --- |
| [1. Foundations](01-foundations.md) | 11-26 18:20 to 11-28 10:29 | The workspace, the model, the tokenizer and data, pretraining on the laptop GPU, fine-tuning, the held-out eval, refinement, DPO, the chat page, the English-mix run. PRs #1 to #9. |
| [2. The whitepaper program](02-whitepaper-program.md) | 11-28 10:26 to now | The 500M-token design, the pipeline, every 50M-token run and its result, the ablations, round two and its controls, the evaluation and fine-tuning changes, and a decision log of every rule and revision. |
| [3. Research and operations](03-research-and-operations.md) | 11-27 to now | The weight study and evolution-strategies notes, the research notes and lab code; every incident and its fix (CUDA after suspend, thermal throttling, reboots, failing tests); the repository's branches, pull requests and CI. |
| [4. Requests](04-requests.md) | 11-26 22:17 to now | Each request made of the project, in order, and what was done in response: how the work was steered. |

Read chapter 2 first for the science, chapter 1 for how the system came to be, chapter 3 for what it took to run it on one laptop, and chapter 4 for the order in which things were asked for.

## The project at a glance

| When (Eastern) | What happened |
| --- | --- |
| 11-26, evening | Workspace, parameter census and CI (#1); forward pass with PyTorch parity (#2); 6,400-token tokenizer (#3); data pipeline (#4); pretraining loop (#6). |
| 11-26, night | First GPU runs: f32 training on CUDA (#7). Fused experts, a bf16 fix, fine-tuning and chat (#8). |
| 11-27, overnight to morning | Fine-tuning on FABLE chat; held-out eval, the loop dial, a refinement pass, self-generated DPO (#9). Refinement kept (16.1% macro accuracy); both DPO runs discarded. |
| 11-27, late morning to 11-28 | A larger English fine-tuning mix, trained across a pause; it scored worse (11.0%) and was not kept. |
| 11-28, morning | The validation-set fix. The goal becomes a whitepaper on the architecture at 10M parameters: the 500M-token design and the resumable pipeline. |
| 11-28, afternoon | First controlled result: as designed, looping loses. 4.200 held-out loss against 4.138 for the same parameters run once. |
| 11-28, evening | Recipe ablations chosen; the weight study starts beside training; research notes, lab code, evolution-strategies notes. |
| 11-29, early morning | State normalization reverses the result: 4.089. Round two designed from a literature review and an independent review. `main` cleaned up (#10). |
| 11-29, morning to afternoon | Round two. Controls added and disclosed: fixed loops plus state norm fail together (4.205); width makes no difference (4.090); the state-norm model run once scores 4.179, so the gain belongs to the loop. Soft routing, the plain recipe and deep supervision do not beat 4.089. Quick-answer fine-tuning data, chat-format scoring, an equal-training-time control, and a stronger 500M baseline. A thermal guard and pause/resume scripts. #11 merged. |
| 11-29, evening | Round two ends: sampled routing (4.176) and the averaged balance loss (4.092) are not adopted, so the rules choose state normalization alone for 500M, against the plain single-pass baseline. A battery-aware guard, `handoff.md`, and #12 merged. Paused for a reboot at 18:35. |
| 11-29, night | The equal-time control: the single-pass model wins, 3.507 against 4.089. It also showed that the 50M learning rate was too low for every model, so the 50M rankings are provisional. Several overstated claims corrected; an auditor for the paper's tables. Rules 7 and 8 added: a learning-rate sweep of both 500M candidates at 50M tokens, then a short horizon check and a `beta2` check before the long runs. |
| 11-30 | Rules 7–8 finished: baseline 4.8e-3 / looped 2.4e-3, `LR500_DIVISOR=1`, both beta2 0.95. 500M baseline done (held-out 2.983, BLiMP 66.8%, mean 38.2%). Looped 500M held-out best **r4 2.912** (lead 0.071); benches overnight. |
| 12-01 | Looped 500M benches done: mean **38.7%** / BLiMP **69.2%** at r4 (vs baseline 38.2% / 66.8%); quick peaks 37.0% at r1. Learning curves started; **paused** mid `curve-loop-4500` for reboot. |
| Next | After reboot: `scripts/resume_all.sh`, finish learning curves, then SFT on two mixes, evaluations, and the second seed. |

## Conventions

- Times are Eastern (UTC-5), as `git log` shows them. Session-record timestamps were converted from UTC.
- Commit hashes are those on `main`. #10 and #11 were rebase-merged, so the pull requests' own commit lists show other hashes for the same commits.
- Numbers come from commits, the docs, and the run logs and reports under `runs/`. That folder is not in git, so a reader of the repository can check the code and the docs but not every log line; the chapters say which source each number came from.
- Where two sources disagreed, the chapters give both. Inconsistencies found while writing this history were fixed in the docs (commit `b7cf869`).
- The chapters were drafted from the git history, the pull requests, the docs, the run logs and the session record, then checked against them. They leave out personal details on purpose.

## Keeping it current

Add to the chapter that owns the topic: runs, rules and results to chapter 2; studies, incidents and repository events to chapter 3; new requests to chapter 4. Update "State now" in chapter 2 and the table above when a phase ends.
