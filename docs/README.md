# Documentation map

Start with the first two. The rest are reference.

## The project and where it stands

| Document | What it is |
| --- | --- |
| [whitepaper.md](whitepaper.md) | The paper draft: what the model is, how it is tested, results as they arrive. |
| [timeline/](timeline/README.md) | The project's history: what was done, when, why, and what came of it, in four chapters. |
| [next-steps.md](next-steps.md) | What "not working" would mean, how to tell a flawed idea from a flawed recipe, and what to do in each case. |
| [architecture.md](architecture.md) | Every design choice explained for a general reader, with diagrams. |

## Studies beyond the main comparison

| Document | What it is |
| --- | --- |
| [weight-study.md](weight-study.md) | Which weights carry the model's answers, how predictable weight edits are, what they break, and how weight changes show up in sampled text. |
| [es-notes.md](es-notes.md) | Notes on training without gradients (evolution strategies, EGGROLL) and a first experiment. |
| [../supplementary/](../supplementary/) | Literature research on training modes, alignment algorithms, and looped mixture-of-experts training, plus the `loopmind-lab` starter crate for trying them. |

## How each stage works

| Document | Stage |
| --- | --- |
| [tokenizer.md](tokenizer.md) | The 6,400-token byte-level BPE. |
| [data.md](data.md) | Pretraining and SFT data: sources, filters, builds. |
| [pretrain.md](pretrain.md) | The pretraining loop, the 4070 runs, the 500M run. |
| [sft.md](sft.md) | Supervised fine-tuning, the chat CLI, the browser chat page. |
| [refine.md](refine.md) | Evaluation, loop-count tuning, the refinement pass, DPO. |
| [framework-decision.md](framework-decision.md) | Why Burn and not Candle. |

## Running things

| Command | What it does |
| --- | --- |
| `scripts/status.py` | One screen: pipeline stage and time left, results so far, GPU, CPU study jobs. |
| `scripts/whitepaper.sh` | The whole whitepaper pipeline. Resumable. |
| `scripts/pause_all.sh`, then `scripts/resume_all.sh` | Stop the pipeline, the CPU jobs, and the thermal guard before a reboot or closing the laptop, and start them again after. Training resumes from its last checkpoint. |
| `scripts/supervise.sh start` | Restarts the pipeline if it dies and resumes after a low-battery stop. Leaves deliberate pauses, and stops that need a decision, alone. |
| `scripts/next_event.sh` | Waits for the next result, choice, pause or problem, prints it, and exits. |
| `scripts/thermal_guard.sh start` | Pauses the CPU jobs when the laptop overheats and clocks its CPU down, which otherwise halves training speed, or runs on battery; resumes them when it cools or is plugged in. At 20% battery it stops everything cleanly with `scripts/pause_all.sh`. |
| `scripts/audit_paper.py` | Checks every cell of the paper's results tables against the result files. Fails on a mismatch and on any cell it cannot check. |
| `scripts/whitepaper_report.py` | Rebuilds `runs/whitepaper/results.md` and its figures. |
| `scripts/weight_study.sh <checkpoint> <loops> <name>` | Attribution, perturbation, and edit studies for one checkpoint, on the CPU. |
| `scripts/jobs.sh add <name> -- <command>` then `scripts/jobs.sh work 3` | A queue for CPU experiments, a few at a time beside GPU training. |

Results live under `runs/` (not in git): `runs/whitepaper/` for the pipeline, `runs/bench/` for benchmark and held-out-loss reports, `runs/study/` for the weight studies.
