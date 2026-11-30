"""Collect the whitepaper results into runs/whitepaper/results.md (and CSVs next to it).

Reads whatever exists so far: runs/bench/*.json from `loopmind bench`, runs/<run>/metrics.jsonl
from training, runs/eval/wp-sft-*.json from `loopmind eval`, and runs/whitepaper/choices.env.
scripts/whitepaper.sh runs it after each stage; it can also be run by hand at any time.

    python3 scripts/whitepaper_report.py
"""

import csv
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WP = ROOT / "runs" / "whitepaper"
BENCH = ROOT / "runs" / "bench"
BIN = ROOT / "target" / "release" / "loopmind"

# name, run dir, bench stage, model config, how it loops in training
COMPARISON = [
    ("LoopMind, loop mean 4", "wp-loop4", "configs/default.toml", "Poisson mean 4, max 16"),
    ("LoopMind, loop mean 8", "wp-loop8", "configs/whitepaper/model-loop8.toml", "Poisson mean 8, max 32"),
    ("No recurrence (same parameters)", "wp-noloop", "configs/whitepaper/model-noloop.toml", "always 1"),
    ("Unshared 10 layers (same compute as r = 4)", "wp-unshared", "configs/whitepaper/model-unshared.toml", "always 1"),
]


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def choices() -> dict:
    values = {}
    path = WP / "choices.env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                values[key] = value
    return values


def params(config: str) -> tuple[str, str]:
    try:
        out = subprocess.run([str(BIN), "params", "--config", str(ROOT / config)],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "?", "?"
    total = re.search(r"^\s*total\s+([\d,]+)", out, re.M)
    active = re.search(r"^\s*active per token\s+([\d,]+)", out, re.M)
    return (total.group(1) if total else "?", active.group(1) if active else "?")


def metrics(run: str) -> list[dict]:
    path = ROOT / "runs" / run / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def last_val(rows: list[dict]) -> dict:
    for row in reversed(rows):
        if row.get("val_loss"):
            return row["val_loss"]
    return {}


def throughput(rows: list[dict]) -> str:
    speeds = [row["tokens_per_sec"] for row in rows if row.get("tokens_per_sec")]
    return f"{sum(speeds) / len(speeds):,.0f}" if speeds else "?"


def held_out(stage: str):
    """runs/bench/val-<stage>.json from `loopmind val-loss`: {"loss": {"r4": ...}, "tokens": ...}."""
    return read_json(BENCH / f"val-{stage}.json")


def by_loops(values: dict) -> list:
    return sorted(((loops_of(key), value) for key, value in values.items()))


def loops_of(key: str) -> int:
    return int(key.lstrip("r"))


def pct(value) -> str:
    return "" if value is None else f"{100 * value:.1f}"


def best(report: dict) -> tuple[str, float]:
    key = max(report["mean"], key=lambda k: report["mean"][k])
    return key, report["mean"][key]


def headline(report: dict, task: str, key: str):
    score = report["tasks"].get(task, {}).get(key)
    if score is None:
        return None
    return score["acc"] if report["headline"][task] == "acc" else score["acc_norm"]


def task_table(rows: list[tuple[str, dict, str]]) -> list[str]:
    """Rows of (label, report, loop key): tasks as columns."""
    tasks = sorted({task for _, report, _ in rows for task in report["tasks"]})
    chance = {}
    for _, report, _ in rows:
        chance.update(report["chance"])
    out = ["| Model | r | " + " | ".join(tasks) + " | Mean |",
           "| --- | ---: |" + " ---: |" * (len(tasks) + 1),
           "| *chance* | | " + " | ".join(pct(chance.get(task)) for task in tasks) + " | |"]
    for label, report, key in rows:
        cells = [pct(headline(report, task, key)) for task in tasks]
        out.append(f"| {label} | {loops_of(key)} | " + " | ".join(cells) + f" | **{pct(report['mean'][key])}** |")
    return out


# Static figures for the paper: light surface, the reference categorical order, 2px lines,
# 8px markers with a surface ring, a legend plus end-of-line labels, recessive grid.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"


def nice_step(span: float) -> float:
    raw = span / 5
    for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100):
        if step >= raw:
            return step
    return raw


def line_chart(path: Path, title: str, x_label: str, y_label: str, series, refs=(), log2=False, x_fmt=str,
               fmt="{:.1f}", markers=True) -> None:
    """series: (name, [(x, y)]) in fixed slot order; refs: (name, y) dashed reference lines."""
    import math
    width, height, left, right, top, bottom = 680, 380, 60, 170, 64, 52
    xs = [x for _, points in series for x, _ in points]
    ys = [y for _, points in series for _, y in points] + [y for _, y in refs]
    if not xs:
        return
    fx = (lambda x: math.log2(x)) if log2 else (lambda x: x)
    x0, x1 = min(map(fx, xs)), max(map(fx, xs))
    x1 = x1 if x1 > x0 else x0 + 1
    step = nice_step(max(ys) - min(ys) or 1)
    y0 = math.floor((min(ys) - step / 2) / step) * step
    y1 = math.ceil((max(ys) + step / 2) / step) * step
    px = lambda x: left + (fx(x) - x0) / (x1 - x0) * (width - left - right)
    py = lambda y: top + (y1 - y) / (y1 - y0) * (height - top - bottom)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Inter, Helvetica, Arial, sans-serif">',
           f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
           f'<text x="{left}" y="22" font-size="15" font-weight="600" fill="{INK}">{title}</text>']
    y = y0
    while y <= y1 + 1e-9:
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(y):.1f}" y2="{py(y):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{left - 8}" y="{py(y) + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">{round(y, 9):g}</text>')
        y += step
    ticks = sorted(set(xs))
    ticks = ticks[:: max(1, -(-len(ticks) // 11))]
    for x in ticks:
        out.append(f'<text x="{px(x):.1f}" y="{height - bottom + 18}" font-size="11" fill="{INK2}" text-anchor="middle">{x_fmt(x)}</text>')
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{height - bottom}" y2="{height - bottom}" stroke="{AXIS}" stroke-width="1"/>')
    out.append(f'<text x="{(left + width - right) / 2:.1f}" y="{height - 10}" font-size="12" fill="{INK2}" text-anchor="middle">{x_label}</text>')
    out.append(f'<text transform="translate(16 {(top + height - bottom) / 2:.1f}) rotate(-90)" font-size="12" fill="{INK2}" text-anchor="middle">{y_label}</text>')
    labels = []  # (y in px, x in px, text, ink): end-of-line and reference labels, spaced below
    for name, value in refs:
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(value):.1f}" y2="{py(value):.1f}" stroke="{INK2}" stroke-width="1.5" stroke-dasharray="5 4"/>')
        labels.append((py(value), width - right + 8, f"{name} {fmt.format(value)}", INK2))
    legend_x = left
    for index, (name, points) in enumerate(series):
        color = SERIES[index % len(SERIES)]
        out.append(f'<line x1="{legend_x}" x2="{legend_x + 18}" y1="42" y2="42" stroke="{color}" stroke-width="2"/>')
        out.append(f'<circle cx="{legend_x + 9}" cy="42" r="4" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
        out.append(f'<text x="{legend_x + 24}" y="46" font-size="12" fill="{INK}">{name}</text>')
        legend_x += 34 + 7 * len(name)
        points = sorted(points)
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for i, (x, y) in enumerate(points))
        out.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        for x, y in points if markers else points[-1:]:
            out.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="4" fill="{color}" stroke="{SURFACE}" stroke-width="2"><title>{name}: {fmt.format(y)} at {x_fmt(x)}</title></circle>')
        last_x, last_y = points[-1]
        labels.append((py(last_y), px(last_x) + 10, f"{name} {fmt.format(last_y)}", INK))
    labels.sort()
    placed = []
    for y_px, x_px, text, ink in labels:
        if placed and y_px < placed[-1] + 13:
            y_px = placed[-1] + 13
        placed.append(y_px)
        out.append(f'<text x="{x_px:.1f}" y="{y_px + 4:.1f}" font-size="11" fill="{ink}">{text}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def easy_after_sft(models: list[tuple[str, str]]) -> list[str]:
    """The easy-question set after SFT: likelihood in plain and chat format, and the
    answers the model generates in chat format, each at its best loop count."""
    rows = []
    for label, stage in models:
        plain = read_json(BENCH / f"quick-{stage}.json")
        chat = read_json(BENCH / f"quick-chat-{stage}.json")
        if not (plain or chat):
            continue
        cells = []
        for report in (plain, chat):
            if report:
                scores = report["tasks"]["quick"]
                key = max(scores, key=lambda k: scores[k]["acc"])
                cells.append(f"{pct(scores[key]['acc'])} (r = {loops_of(key)})")
            else:
                cells.append("")
        generated = {key: score["generated"] for key, score in (chat or {"tasks": {"quick": {}}})["tasks"]["quick"].items()
                     if score.get("generated")}
        if generated:
            # An answer that runs to the limit can name a choice in passing, so the stricter
            # share is shown; reports from before it existed fall back to the loose one.
            said = "said_and_stopped" if all("said_and_stopped" in answers for answers in generated.values()) else "said"
            key = max(generated, key=lambda k: generated[k][said])
            answers = generated[key]
            cells += [f"{pct(answers[said])} (r = {loops_of(key)})", pct(answers["stopped"]),
                      pct(answers["repeated"]), f"{answers['mean_tokens']:.1f}"]
        else:
            cells += ["", "", "", ""]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    if not rows:
        return []
    return ["", "### Easy questions after SFT", "",
            "400 four-choice questions (evals/quick.jsonl). *Likelihood* is the share where the correct choice is "
            "the most likely of the four (chance 25%), in the plain layout and in the chat template. *Says it* is "
            "the share of greedy answers of at most 32 tokens that name the correct choice before any other and end "
            "on their own; it has no chance level. *Stops* and *repeats* describe those answers at the same loop count.", "",
            "| Model | Likelihood, plain | Likelihood, chat | Says it | Stops | Repeats | Mean tokens |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"] + rows


def main() -> None:
    WP.mkdir(parents=True, exist_ok=True)
    picked = choices()
    out = ["# Whitepaper results", "",
           "Generated by `scripts/whitepaper_report.py` from the runs present when it ran. "
           "Benchmarks are zero-shot log-likelihood scores in percent (`acc_norm`, or `acc` for BLiMP "
           "and LAMBADA); docs/whitepaper.md describes the setup.", ""]
    if picked:
        out += ["Pipeline choices: " + ", ".join(f"`{k}={v}`" for k, v in picked.items()), ""]

    out += ["## Models", "", "| Model | Total params | Active params | Loops in training |",
            "| --- | ---: | ---: | --- |"]
    for label, _, config, loops in COMPARISON:
        total, active = params(config)
        out.append(f"| {label} | {total} | {active} | {loops} |")
    out.append("")

    loop4_run = Path(picked.get("LOOP4_RUN", "runs/wp-loop4")).name
    runs50 = [(label, loop4_run if stage == "wp-loop4" else stage, stage) for label, stage, _, _ in COMPARISON]
    out += ["## 50M tokens: held-out loss and training speed", "",
            "Next-token loss in nats per token at the end of training, lower is better. A row marked "
            "*full* is over the whole 50M-mix validation split (480 sequences, 491,520 tokens, the same "
            "for every model); otherwise it is the last in-training validation, on 64 sequences.", "",
            "| Model | Split | r = 1 | r = 2 | r = 4 | r = 8 | r = 16 | r = 32 | Train tokens/s |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    loss_series, loss_refs = [], []
    for label, run, stage in runs50:
        rows = metrics(run)
        full = held_out(stage)
        if not rows and not full:
            continue
        val = full["loss"] if full else last_val(rows)
        cells = [f"{val[f'r{r}']:.3f}" if f"r{r}" in val else "" for r in (1, 2, 4, 8, 16, 32)]
        out.append(f"| {label} | {'full' if full else '64 seq'} | " + " | ".join(cells) + f" | {throughput(rows)} |")
        if full and len(val) > 1:
            loss_series.append((label.replace("LoopMind, ", ""), by_loops(val)))
        elif full:
            loss_refs.append((label.split(" (")[0], val["r1"]))
    out.append("")
    if loss_series:
        line_chart(WP / "fig-loss-50m.svg", "Held-out loss by loop count at inference, 50M tokens (lower is better)",
                   "loops at inference (r)", "loss, nats per token", loss_series, loss_refs, log2=True, fmt="{:.3f}")
        out += ["![Held-out loss by r at 50M tokens](fig-loss-50m.svg)", ""]

    reports = {stage: read_json(BENCH / f"{stage}.json") for _, _, stage in runs50}
    have = [(label, reports[stage]) for label, _, stage in runs50 if reports[stage]]
    if have:
        out += ["## 50M tokens: benchmarks at each model's best loop count", ""]
        out += task_table([(label, report, best(report)[0]) for label, report in have])
        out += ["", "## Test-time loops: benchmark mean by r", "",
                "| Model | " + " | ".join(f"r = {r}" for r in (1, 2, 4, 8, 16, 32)) + " |",
                "| --- |" + " ---: |" * 6]
        scaling = []
        for label, report in have:
            cells = [pct(report["mean"].get(f"r{r}")) for r in (1, 2, 4, 8, 16, 32)]
            out.append(f"| {label} | " + " | ".join(cells) + " |")
            for key, value in report["mean"].items():
                scaling.append({"model": label, "loops": loops_of(key), "mean": value})
        looped = [(label.replace("LoopMind, ", ""), [(loops_of(k), 100 * v) for k, v in report["mean"].items()])
                  for label, report in have if len(report["mean"]) > 1]
        refs = [(label.split(" (")[0], 100 * report["mean"]["r1"]) for label, report in have
                if len(report["mean"]) == 1 and "r1" in report["mean"]]
        if looped:
            line_chart(WP / "fig-scaling-50m.svg", "Benchmark mean by loop count at inference, 50M tokens",
                       "loops at inference (r)", "mean accuracy, %", looped, refs, log2=True)
            out += ["![Benchmark mean by r at 50M tokens](fig-scaling-50m.svg)", ""]
        with open(WP / "scaling-50m.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, ["model", "loops", "mean"])
            writer.writeheader()
            writer.writerows(scaling)
        out.append("")

    def quick_score(stage: str, key: str) -> str:
        """Accuracy on the easy-question set (evals/quick.jsonl) at loop count `key`."""
        report = read_json(BENCH / f"quick-{stage}.json")
        if not report or "quick" not in report["tasks"]:
            return ""
        scores = report["tasks"]["quick"]
        score = scores.get(key) or scores[min(scores, key=loops_of)]
        return pct(score["acc_norm"])

    def variant_rows(variants) -> list[str]:
        rows = []
        for label, stage in variants:
            full = held_out(stage)
            if not full:
                continue
            val = full["loss"]
            best_r, best_loss = min(by_loops(val), key=lambda p: p[1])
            key = f"r{best_r}"
            bench = read_json(BENCH / f"{stage}.json")
            blimp = ""
            if bench and "blimp" in bench["tasks"]:
                scores = bench["tasks"]["blimp"]
                blimp = pct((scores.get(key) or scores[max(scores, key=loops_of)])["acc"])
            cells = [f"{val[f'r{r}']:.3f}" if f"r{r}" in val else "" for r in (1, 2, 4, 8, 16, 32)]
            rows.append(f"| {label} | " + " | ".join(cells) + f" | **{best_loss:.3f}** (r = {best_r}) | {blimp} | "
                        f"{quick_score(stage, key)} | {throughput(metrics(stage))} |")
        return rows

    header = ["| Model | r = 1 | r = 2 | r = 4 | r = 8 | r = 16 | r = 32 | Best | BLiMP | Easy questions | Train tokens/s |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    references = variant_rows([("LoopMind as designed", "wp-loop4"), ("No recurrence", "wp-noloop")])
    ablation_rows = variant_rows([
        ("State normalized after re-injection", "wp-abl-statenorm"),
        ("Fixed loop count of 4", "wp-abl-fixed4"),
        ("Gradients through all passes, capped at 8", "wp-abl-fullbptt"),
        ("Loop mean 2", "wp-abl-loop2")])
    recipe = [("As designed", "wp-loop4"), ("State norm", "wp-abl-statenorm"),
              ("Fixed loops", "wp-abl-fixed4"), ("Fixed loops + state norm", "wp-r2-base")]
    recipe_series = [(label, by_loops(held_out(stage)["loss"])) for label, stage in recipe if held_out(stage)]
    once = held_out("wp-noloop")
    if len(recipe_series) > 1:
        line_chart(WP / "fig-recipe-50m.svg", "Held-out loss by loop count: four training recipes, 50M tokens (lower is better)",
                   "loops at inference (r)", "loss, nats per token", recipe_series,
                   [("No recurrence", once["loss"]["r1"])] if once else [], log2=True, fmt="{:.3f}")
    # In-training validation of the main comparison, as the gap to the no-recurrence model
    # at the same step: the curves themselves overlap at any readable scale.
    def val_curve(run):
        return {row["step"]: min(row["val_loss"].values()) for row in metrics(run) if row.get("val_loss")}
    reference = val_curve("wp-noloop")
    curves = []
    for label, run in [("Looped, state norm", "wp-abl-statenorm"), ("As designed", "wp-loop4"),
                       ("State norm, run once", "wp-statenorm-noloop")]:
        own = val_curve(run)
        points = [(step * 32768 / 1e6, own[step] - reference[step]) for step in sorted(own)
                  if step in reference and step >= 200]
        if points:
            curves.append((label, points))
    if reference and len(curves) > 1:
        line_chart(WP / "fig-curves-50m.svg", "Validation loss minus the no-recurrence model's, while training (below 0 is better)",
                   "tokens seen (millions)", "difference in loss, nats per token", curves,
                   [("No recurrence", 0.0)], x_fmt=lambda x: f"{x:.0f}", fmt="{:+.3f}", markers=False)
    if ablation_rows:
        out += ["## Recipe ablations at 50M tokens", "",
                "Each ablation is LoopMind (loop mean 4) with one change, trained and scored like the 50M runs above. "
                "Held-out loss on the full validation split by r. BLiMP and the easy-question set (chance 25%) "
                "are at the best loop count.", ""] + header + references + ablation_rows + [""]
    # A variant trained after the base control carries the name wp-r2b-X when the control
    # changed its settings (scripts/whitepaper_select.py); both names are listed.
    later = [("Soft routing", "soft"), ("Sampled routing in training", "sampled"),
             ("Plain recipe, 4 loops", "plain4"), ("Plain recipe, 2 loops", "plain2"),
             ("Deep supervision", "deep"), ("Averaged balance loss", "balance")]
    round_two = variant_rows(
        [("Second seed of the no-recurrence model", "wp-noloop-s7"),
         ("State normalized, no loop", "wp-statenorm-noloop"),
         ("The base alone (control)", "wp-r2-base"),
         ("Top-8 experts", "wp-r2-w8"),
         ("Top-8 experts, no loop", "wp-r2-w8-noloop"),
         ("Top-8 experts, as revised after the control", "wp-r2b-w8")]
        + [(label, f"wp-r2-{name}") for label, name in later]
        + [(f"{label}, as revised after the control", f"wp-r2b-{name}") for label, name in later]
        + [("Chosen combination", "wp-r2-combo")])
    if round_two:
        base = picked.get("R2_BASE", "").strip("'") or "nothing"
        chosen = picked.get("R2_SETTINGS", "").strip("'")
        out += ["## Round two at 50M tokens", "",
                f"Looped variants built on LoopMind plus the ablations carried forward ({base}). "
                + (f"Chosen for the long runs: `{chosen}`." if chosen else "The long-run configuration has not been chosen yet."), ""]
        out += header + references + round_two + [""]

    # Equal training time: the single-pass baseline trained for as long as the looped model.
    timed = held_out("wp-time-baseline")
    looped_stage = picked.get("LONG_STAGE", "")
    baseline_stage = picked.get("LONG_BASELINE_STAGE", "")
    if timed and looped_stage and held_out(looped_stage):
        speeds = picked.get("EQUAL_TIME_SPEEDS", "/").split("/")
        steps = int(picked.get("EQUAL_TIME_STEPS", "0") or 0)
        rows = [("Looped model, 50M tokens", looped_stage, "1,526"),
                ("Single-pass baseline, 50M tokens", baseline_stage, "1,526"),
                (f"Single-pass baseline, {steps * 32768 / 1e6:.0f}M tokens (equal time)", "wp-time-baseline", f"{steps:,}")]
        out += ["## Equal training time at 50M scale", "",
                f"Measured back to back, the looped model trained at {speeds[0]} tokens/s and the baseline at {speeds[-1]}. "
                "The baseline was trained again for as many steps as it runs in the looped model's training time, on a "
                "random sample of the 500M build of the same sources, and scored on the same 50M validation split.", "",
                "| Model | Steps | Held-out loss (best r) |", "| --- | ---: | ---: |"]
        for label, stage, count in rows:
            report = held_out(stage)
            if report:
                key, value = min(report["loss"].items(), key=lambda kv: kv[1])
                out.append(f"| {label} | {count} | {value:.3f} ({key}) |")
        out.append("")

    # Rule 7: the learning-rate sweep.
    rates = ["6e-4", "1.2e-3", "2.4e-3", "4.8e-3", "9.6e-3"]
    sweep_rows = []
    for label, key, first in (("Looped, state normalized", "loop", "wp-abl-statenorm"), ("Single pass", "base", "wp-noloop")):
        cells = []
        for index, rate in enumerate(rates):
            report = held_out(first if index == 0 else f"wp-lr-{key}-{rate}")
            finite = [v for v in (report or {"loss": {}})["loss"].values() if isinstance(v, (int, float)) and v == v]
            cells.append(f"{min(finite):.3f}" if finite else ("diverged" if report else ""))
        sweep_rows.append(f"| {label} | " + " | ".join(cells) + " |")
    if any(held_out(f"wp-lr-{key}-{rate}") for key in ("loop", "base") for rate in rates):
        out += ["## Learning-rate sweep at 50M tokens", "", "Best held-out loss over r, by peak learning rate.", "",
                "| Model | " + " | ".join(rates) + " |", "| --- |" + " ---: |" * len(rates)] + sweep_rows + [""]

    big = [("LoopMind, 500M tokens", "pretrain-500m", "wp-500m-loop"),
           ("No recurrence, 500M tokens", "wp-500m-noloop", "wp-500m-noloop")]
    big_reports = [(label, run, read_json(BENCH / f"{stage}.json")) for label, run, stage in big]
    if any(report for _, _, report in big_reports):
        out += ["## 500M tokens", ""]
        rows = [(label, report, best(report)[0]) for label, _, report in big_reports if report]
        out += task_table(rows)
        loop_report = big_reports[0][2]
        base_report = big_reports[1][2]
        if loop_report and len(loop_report["mean"]) > 1:
            refs = [("No recurrence", 100 * base_report["mean"]["r1"])] if base_report and "r1" in base_report["mean"] else []
            line_chart(WP / "fig-scaling-500m.svg", "Benchmark mean by loop count at inference, 500M tokens",
                       "loops at inference (r)", "mean accuracy, %",
                       [("LoopMind", [(loops_of(k), 100 * v) for k, v in loop_report["mean"].items()])], refs, log2=True)
            out += ["", "![Benchmark mean by r at 500M tokens](fig-scaling-500m.svg)"]
        if loop_report:
            out += ["", "LoopMind at 500M tokens by r: " + ", ".join(
                f"r = {loops_of(k)}: {pct(v)}" for k, v in sorted(loop_report["mean"].items(), key=lambda kv: loops_of(kv[0])))]
        out.append("")

    big_metrics = [(label, stage, metrics(run)) for label, run, stage in big]
    if any(rows for _, _, rows in big_metrics):
        out += ["## 500M tokens: held-out loss", "",
                "Final loss over 960 validation sequences of the 500M mix when `full`, else the last "
                "in-training validation on 64 sequences.", "",
                "| Model | Split | Loss by r | Train tokens/s |", "| --- | --- | --- | ---: |"]
        curves = []
        for label, stage, rows in big_metrics:
            if not rows:
                continue
            full = held_out(stage)
            val = full["loss"] if full else last_val(rows)
            text = ", ".join(f"r{r} {v:.3f}" for r, v in by_loops(val))
            out.append(f"| {label} | {'full' if full else '64 seq'} | {text} | {throughput(rows)} |")
            name = label.split(",")[0]
            keys = ["r1"] if len(val) == 1 else ["r1", "r4", "r8"]
            for key in keys:
                points = [(row["step"] * 32768, row["val_loss"][key]) for row in rows
                          if row.get("val_loss") and key in row["val_loss"] and row["step"] >= 500]
                if points:
                    curves.append((f"{name} r = {loops_of(key)}", points))
        if curves:
            line_chart(WP / "fig-loss-curve-500m.svg", "Validation loss while training on 500M tokens (lower is better)",
                       "tokens seen", "loss, nats per token", curves, x_fmt=lambda x: f"{x / 1e6:.0f}M",
                       fmt="{:.3f}", markers=False)
            out += ["", "![Validation loss while training](fig-loss-curve-500m.svg)"]
        out.append("")

    curve = []
    for path in sorted(BENCH.glob("curve-*.json")):
        match = re.match(r"curve-(loop|noloop)-(\d+)", path.stem)
        report = read_json(path)
        if match and report:
            for key, value in report["mean"].items():
                curve.append({"model": match.group(1), "step": int(match.group(2)),
                              "tokens": int(match.group(2)) * 32768, "loops": loops_of(key), "mean": value})
    if curve:
        curve.sort(key=lambda row: (row["model"], row["loops"], row["step"]))
        with open(WP / "curve-500m.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, ["model", "step", "tokens", "loops", "mean"])
            writer.writeheader()
            writer.writerows(curve)
        series = sorted({(row["model"], row["loops"]) for row in curve}, key=lambda s: (s[0] != "loop", s[1]))
        line_chart(WP / "fig-curve-500m.svg", "Benchmark mean while training on 500M tokens (1,000 items per task)",
                   "tokens seen", "mean accuracy, %",
                   [(f"{'LoopMind' if m == 'loop' else 'No recurrence'} r = {r}",
                     [(row["tokens"], 100 * row["mean"]) for row in curve if row["model"] == m and row["loops"] == r])
                    for m, r in series], x_fmt=lambda x: f"{x / 1e6:.0f}M")
        steps = sorted({row["step"] for row in curve})
        out += ["## Learning curves (1,000 items per task)", "", "![Learning curves](fig-curve-500m.svg)", "",
                "| Tokens seen | " + " | ".join(f"{m} r = {r}" for m, r in series) + " |",
                "| ---: |" + " ---: |" * len(series)]
        for step in steps:
            cells = []
            for model, loops in series:
                hit = [row["mean"] for row in curve if row["model"] == model and row["loops"] == loops and row["step"] == step]
                cells.append(pct(hit[0]) if hit else "")
            out.append(f"| {step * 32768 / 1e6:.0f}M | " + " | ".join(cells) + " |")
        out.append("")

    pairs = [("No recurrence, as designed", "wp-noloop", "wp-noloop-s7"),
             ("Chosen looped model, at its best rate", picked.get("SWEEP_LOOP_STAGE", ""), "wp-long-s7")]
    # The 500M baseline's own pair, unless it is the plain no-recurrence model above.
    baseline = picked.get("SWEEP_BASE_STAGE", "")
    if baseline and baseline != "wp-noloop":
        pairs.append(("Single-pass baseline", baseline, "wp-long-noloop-s7"))
    seed_rows = []
    for label, first, second in pairs:
        a, b = held_out(first), held_out(second)
        if a and b:
            (ra, va), (rb, vb) = (min(by_loops(x["loss"]), key=lambda p: p[1]) for x in (a, b))
            bench_a, bench_b = read_json(BENCH / f"{first}.json"), read_json(BENCH / f"{second}.json")
            blimp = ""
            if bench_a and bench_b:
                key = "r4" if "r4" in bench_a["mean"] and "r4" in bench_b["mean"] else "r1"
                blimp = f"{pct(headline(bench_a, 'blimp', key))} / {pct(headline(bench_b, 'blimp', key))}"
            seed_rows.append(f"| {label} | {va:.3f} (r = {ra}) | {vb:.3f} (r = {rb}) | {abs(va - vb):.3f} | {blimp} |")
    if seed_rows:
        out += ["## Seed spread at 50M tokens", "",
                "Best held-out loss over r on the full validation split, and BLiMP accuracy at r = 4 (r = 1 without recurrence).", "",
                "| Model | Seed 42 | Seed 7 | Difference | BLiMP, seed 42 / 7 |",
                "| --- | ---: | ---: | ---: | ---: |"] + seed_rows + [""]

    sft = [("Looped model, quick-question mix", "wp-sftq-loop"),
           ("Single-pass baseline, quick-question mix", "wp-sftq-noloop"),
           ("Looped model, general chat mix", "wp-sft-loop"),
           ("Single-pass baseline, general chat mix", "wp-sft-noloop")]
    sft_rows = []
    for label, stage in sft:
        evaluation = read_json(ROOT / "runs" / "eval" / f"{stage}.json")
        bench = read_json(BENCH / f"{stage}.json")
        if evaluation or bench:
            sft_rows.append((label, evaluation, bench))
    if sft_rows:
        out += ["## After SFT", "", "| Model | FABLE eval loss (best r) | FABLE answers, macro | Benchmark mean (best r) |",
                "| --- | ---: | ---: | ---: |"]
        for label, evaluation, bench in sft_rows:
            loss = macro = mean = ""
            if evaluation:
                key = min(evaluation["nll"], key=lambda k: evaluation["nll"][k])
                loss = f"{evaluation['nll'][key]:.3f} (r = {loops_of(key)})"
                macro = f"{100 * evaluation['recommended']['macro_accuracy']:.1f}% (r = {evaluation['recommended']['loops']})"
            if bench:
                key, value = best(bench)
                mean = f"{pct(value)} (r = {loops_of(key)})"
            out.append(f"| {label} | {loss} | {macro} | {mean} |")
        out += easy_after_sft(sft)
        for label, evaluation, _ in sft_rows:
            if evaluation and evaluation.get("smoke"):
                out += ["", f"### {label}: chat samples", ""]
                for sample in evaluation["smoke"][:4]:
                    prompt = sample.get("prompt", "")
                    answer = sample.get("answer", sample.get("text", ""))
                    out += [f"**{prompt}**", "", "```text", str(answer)[:600], "```", ""]
        out.append("")

    # The paper embeds the figures from docs/figures, which is tracked.
    figures = ROOT / "docs" / "figures"
    figures.mkdir(exist_ok=True)
    for figure in sorted(WP.glob("fig-*.svg")):
        text = figure.read_text()
        target = figures / figure.name
        if not target.exists() or target.read_text() != text:
            target.write_text(text)

    (WP / "results.md").write_text("\n".join(out) + "\n")
    print(WP / "results.md")


if __name__ == "__main__":
    main()
