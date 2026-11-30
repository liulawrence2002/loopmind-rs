# Handoff

How to restart the LoopMind work after a reboot or a break, and what to do next. Written for the project owner and for whoever picks up the work, including a coding assistant pointed at this file. Last updated 2026-11-29, about 18:30 Eastern, at the end of round two.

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
- **The 50M learning rate was too low, for every model.** It is the edge of a two-point grid, and the same model at the same tokens is 0.24 better when its rate is not decayed early. Treat the 50M rankings as provisional until a sweep covers both the looped and the single-pass model.
- The full account is in [docs/whitepaper.md](docs/whitepaper.md), and the history in [docs/timeline/](docs/timeline/README.md).

**What the pipeline does next**, in order, with rough durations on this laptop. The choice is already recorded in `runs/whitepaper/choices.env` (`LONG_STAGE=wp-abl-statenorm`, `LONG_BASELINE_STAGE=wp-noloop`), so on resume the pipeline starts at stage 3e:

| Stage | What | About |
| --- | --- | ---: |
| 3d | Record the choice in `runs/whitepaper/choices.env` (done before the stop) | done |
| 3e | Equal-time control (rule 6): measure both speeds, then train the baseline for the looped model's training time on 500M-build data | 1.5 h |
| 4 | 500M single-pass baseline (`runs/wp-500m-noloop`), then the 500M looped model (`runs/pretrain-500m`) | 5 h, then 12 h |
| 5 | Learning curves from 500M checkpoints | 1–2 h |
| 6 | Fine-tuning both 500M models on the quick-question mix, then the general chat mix, with evals | several hours |
| 7 | Second seed of the chosen looped model at 50M | 1.5 h |

## 4. Results to write up as they land

- **Equal-time control (rule 6, docs/whitepaper.md Section 4.6).** The looped model counts as the better use of training time only if its loss (4.089) beats this run's by 0.03. Higher by 0.03 means the loop costs more time than it is worth; in between is a tie. Write it into Sections 5.2 and 6 either way.
- **500M runs.** Sections 5.6 and 5.5, and the abstract.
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
