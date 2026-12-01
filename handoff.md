# Handoff

How to restart the LoopMind work after a reboot or a break, and what to do next. Written for the project owner and for whoever picks up the work, including a coding assistant pointed at this file. Last updated 2026-12-01, about 00:26 Eastern: **PAUSED for reboot.** Resume with `scripts/resume_all.sh`. Will continue learning curves at `curve-loop-4500` (noloop-1500/3000 and loop-1500/3000 done).

## 1. After a reboot

1. Plug in the charger and keep the lid open. On battery the guard stops everything at 20%, and a suspend breaks CUDA until the driver is reloaded.
   Set the power profile back to normal if it is not: `powerprofilesctl get` should not say `power-saver` (`powerprofilesctl set balanced` changes it). The equal-time probe waits for both.
2. From the repository root:

   ```bash
   scripts/resume_all.sh
   ```

   It removes the pause marker (`runs/PAUSED`), repairs a cut-off checkpoint if it finds one, and starts the pipeline, the thermal guard, and one CPU job worker. Running it twice is harmless.
3. Check that it is running:

   ```bash
   python3 scripts/status.py
   ```

   Expect `running:` and a training or probe stage on the first line, and no `PAUSED ON PURPOSE`.
4. If the status says `waiting for CUDA`, the GPU driver needs reloading. Stop any other program that is using the GPU, then:

   ```bash
   sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm
   ```

   or reboot again. The pipeline retries every 5 minutes on its own.

To stop everything cleanly before another reboot: `scripts/pause_all.sh`. Training resumes from its last checkpoint, every 250 steps on the 50M runs.

## 2. Getting the assistant back on track

Start a session in the repository and say:

> Read handoff.md and continue the whitepaper work.

For the self-pacing loop used so far, also paste:

> /loop Continue improving the LoopMind project toward a publishable whitepaper on a small general looped model. Each iteration: (1) run scripts/status.py and check the whitepaper pipeline, the CPU study queue, and any finished watchers or agents; fix anything stopped, stalled, or waiting on CUDA, and never edit scripts/whitepaper.sh or switch git trees while the pipeline is running except at a stage boundary with a stop and restart. (2) For every new result, read it, check it against the rules written beforehand, and write it into docs/whitepaper.md, docs/weight-study.md, docs/es-notes.md, or docs/next-steps.md with honest caveats. (3) Pick the single most valuable next improvement that does not disturb the GPU pipeline and do it, with tests. (4) Commit on a working branch with clear messages; open a pull request to main when a coherent batch is ready and CI is green. Keep CPU jobs to about two at once. Tell the user plainly about any result that changes the plan.

## 3. Where things stand

**Results at 50M tokens** (held-out loss, lower is better; one run each unless noted):

| Model | Loss |
| --- | ---: |
| Unshared 10 layers, 30M parameters, same compute | 3.991 |
| **Looped, state normalized (the chosen model)** | **4.089** |
| Same, 8 active experts | 4.090 |
| Same, averaged balance loss | 4.092 |
| Same, loss on an earlier pass | 4.112 |
| Plain recipe, 2 loops | 4.128 |
| No recurrence (two seeds: 4.138, 4.141) | 4.138 |
| Same, soft routing | 4.139 |
| Same, sampled routing | 4.176 |
| State-normalized model trained to run once | 4.179 |
| Looped, as first designed | 4.200 |
| Fixed loops with state norm | 4.205 |
| Plain recipe, 4 loops | 4.221 |

- The looped model leads its exact single-pass twin by 0.090 and the best single-pass model by 0.049, against a seed gap of 0.003.
- Round two is complete. No variant beat state normalization alone by the 0.03 threshold, so the rules choose it for the 500M runs. The 500M baseline is the plain no-recurrence model, the stronger single pass at 50M.
- **Equal training time: the loop loses, 4.089 against 3.507** (rule 6, decided 11-29 21:45).
- **The 50M learning rate was too low, for every model.** It is the edge of a two-point grid, and the same model at the same tokens is 0.24 better when its rate is not decayed early. Treat the 50M rankings as provisional until the rule-7 sweep finishes for both models.
- **Learning-rate sweep (rule 7): done.** Single-pass: 6e-4 → 4.138, 1.2e-3 → 3.797, 2.4e-3 → 3.666, **4.8e-3 → 3.654 (best)**, 9.6e-3 → 3.909. Looped: 6e-4 → 4.089, 1.2e-3 → 3.848, **2.4e-3 → 3.637 (best)**, 4.8e-3 → 4.112 (BLiMP 56.7/57.9/58.2%; no 9.6e-3). Looped best edges single-pass by 0.017 — short of the 0.03 “lead” bar. 500M rates so far: baseline **4.8e-3**, looped **2.4e-3**. **Rules 7–8 done.** Sweep: baseline best **4.8e-3 → 3.654**; looped best **2.4e-3 → 3.637**. Horizon: **`LR500_DIVISOR=1`**. Beta2: both keep **0.95** (0.997 lost: base 3.726, loop 3.680; BLiMP 59.7/61.1/61.7%). **`wp-500m-noloop` finished** (4.8e-3, beta2=0.95): train 2.989, **held-out r1 2.983**, bench mean **38.2%**, BLiMP **66.8%**, quick **36.5%**. **`wp-500m-loop` finished** (2.4e-3, beta2=0.95): train loss **3.024**. **Final held-out** (960 seq): r1 **3.087**, r2 2.955, **r4 2.912** (best), r8 2.918, r16 2.926, r32 2.929. Best beats baseline r1 **2.983** by **0.071** (≥0.03). **Benches done**: mean r1 37.8%, r2 38.6%, **r4 38.7%**, r8 38.5%, r16 38.5%, r32 38.5%; BLiMP r1 65.6%, r2 68.5%, **r4 69.2%**, r8 69.2%, r16 69.1%, r32 68.9%; quick r1 **37.0%**, r2 36.0%, r4 35.2%, r8 33.2%, r16 34.5%, r32 34.2%. Learning curves **paused** mid `curve-loop-4500` (1500+3000 done for both models); resume after reboot, then SFT. The stopped 500M baseline at 6e-4 is not resumed.
- The full account is in [docs/whitepaper.md](docs/whitepaper.md), and the history in [docs/timeline/](docs/timeline/README.md).

**What the pipeline does next**, in order, with rough durations on this laptop. Long-run choices are already in `runs/whitepaper/choices.env` (`LONG_STAGE=wp-abl-statenorm`, `LONG_BASELINE_STAGE=wp-noloop`). On resume the pipeline continues the unfinished stage from `runs/whitepaper/STATUS`:

| Stage | What | About |
| --- | --- | ---: |
| 3d | Record the choice in `runs/whitepaper/choices.env` | done |
| 3e | Equal-time control (rule 6) | done (3.507) |
| 3f | Learning-rate sweep (rule 7): baseline rates, then looped rates; each model's 500M run uses its own best | done |
| 3g | Rule 8: short horizon rate check on the baseline, then a `beta2=0.997` check on each model | done |
| 4 | 500M single-pass baseline (`runs/wp-500m-noloop`), then the 500M looped model (`runs/pretrain-500m`), at 4.8e-3 / 2.4e-3 with beta2=0.95 | done (baseline val 2.983 / BLiMP 66.8% / mean 38.2%; looped best **r4 2.912** / BLiMP **69.2%** / mean **38.7%**) |
| 5 | Learning curves from 500M checkpoints | **paused** mid `curve-loop-4500` (loop/noloop 1500+3000 done); resume after reboot |
| 6 | Fine-tuning both 500M models on the quick-question mix, then the general chat mix, with evals | several hours |
| 7 | Second seed of the chosen looped model at 50M | 1.5 h |

## 4. Results to write up as they land

- **Equal-time control (rule 6, docs/whitepaper.md Section 4.6).** Done: 3.507 against 4.089. Keep Sections 5.2 and 6 honest about the loop losing on training time, and about the schedule/LR confound.
- **Learning-rate sweep (rule 7).** Done; table and `choices.env` recorded. No equal-token claim until both 500M finals are in.
- **Rule 8 checks.** Done: `LR500_DIVISOR=1`, both `beta2=0.95`.
- **500M runs.** Both pretrains and benches are in Section 5.6 and `results.md`. Learning curves next (still pending in the abstract); then SFT (5.8). Rerun `audit_paper.py` after any further table edits.
- **Fine-tuning.** Section 5.8. The headline is `said_and_stopped` on the easy questions in chat format, beside likelihood. The CPU rehearsal at 50M showed that the quick mix teaches short answers that stop, but not facts.
- **Second seed.** Section 5.7.
- Each new result also goes in the timeline (chapter 2, "State now", and the table in `docs/timeline/README.md`).

## 5. Rules for whoever continues

- **The supervisor** (`scripts/supervise.sh`, started by `resume_all.sh`) restarts a pipeline that dies and resumes after a low-battery stop. Run `scripts/supervise.sh stop` before stopping the pipeline to change its script, and `start` afterwards, or it will start the pipeline again within a minute. To wait for the next thing that needs attention, run `scripts/next_event.sh`.
- **The pipeline.** Never edit `scripts/whitepaper.sh`, and never rebuild `target/release/loopmind`, while the pipeline runs. Stage a new script in a scratch copy and a new binary with `CARGO_TARGET_DIR=target-next`. Install both at a stage boundary: kill the script and its job by PID (never `pkill -f`), copy, `bash -n`, relaunch with `setsid nohup scripts/whitepaper.sh > /dev/null 2>&1 < /dev/null &`. A script and a binary that depend on each other go in together.
- **Rules before results.** Every choice comes from `scripts/whitepaper_select.py` and Section 4.6 of the paper. A new or changed rule is written into Section 4.6, with the date and what was known at that moment, before the run it decides. `python3 scripts/test_whitepaper_select.py` checks the rules.
- **Honest write-ups.** After any change to a results table, run `python3 scripts/audit_paper.py`: it checks every cell of Section 5 against the result files and fails on anything it cannot check. Say "verified" only when it passes. Every number comes from a file (`runs/bench/val-*.json`, `runs/bench/*.json`, `runs/<run>/metrics.jsonl`). Say when a result goes against the hypothesis, and mark interpretations as such.
- **The machine.** Keep the thermal guard running (`scripts/thermal_guard.sh start`) whenever CPU jobs run, and keep to about two CPU jobs. Avoid heavy builds during fast single-pass training. CPU study jobs go through `scripts/jobs.sh`.
- **Git.** Work on a branch, open a pull request, merge only when CI is green and the owner agrees, and keep `main` linear (rebase merges). Force-pushing and deleting remote branches are refused by the assistant's permissions, so leave those to the owner. Tests run single-threaded: `cargo test --workspace -- --test-threads=1`.
- **The repository is public.** Leave out names, emails, home-directory paths, and personal details.

## 6. Open items for the owner

- **Merge the round-two pull request** from `claude/round-two-results`: the last round-two results, the twin weight study, and this file.
- **Delete the two old branches.** Both are fully contained in `main`; the assistant is not allowed to delete them:

  ```bash
  git branch -D claude/whitepaper-results claude/whitepaper-next
  git push origin --delete claude/whitepaper-results claude/whitepaper-next
  ```

- **Undecided:** where the paper will be published, the author line, and whether to release the weights. The data includes CC-BY-SA text, which matters for the weights' licence.

## 7. Where things are

| What | Where |
| --- | --- |
| Paper draft | `docs/whitepaper.md` (rules in Section 4.6) |
| History | `docs/timeline/` |
| Pipeline state | `runs/whitepaper/STATUS`, `pipeline.log`, `choices.env`, `results.md` |
| One-screen status | `python3 scripts/status.py` |
| Selection rules | `scripts/whitepaper_select.py`, tested by `scripts/test_whitepaper_select.py` |
| Weight study | `docs/weight-study.md`; reports in `runs/study/` |
| Fine-tuning data and scoring | `docs/data.md` ("Quick pairs"), `docs/sft.md`, `evals/README.md` |
| What to do if a claim fails | `docs/next-steps.md` |

`runs/` and `data/` are not in git; they live only on this machine.
