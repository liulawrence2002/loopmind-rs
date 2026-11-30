#!/usr/bin/env python3
"""Choose the looped model for the long runs from the 50M-token results.

Two commands, both printing shell-style `KEY=value` lines for scripts/whitepaper.sh:

    scripts/whitepaper_select.py base      # after the first four ablations
    scripts/whitepaper_select.py final     # after the round-two variants

The rules were written before the round-two variants were trained (docs/whitepaper.md,
Section 4.6). Loss is the best held-out loss over loop counts on the full validation
split, from runs/bench/val-<stage>.json. A change is adopted only when it beats what it
replaces by the threshold T, and its lead in the in-training validation must hold at
steps 1,000 and 1,500 without halving between them, so that one lucky reading at the end
of a run is not enough.

`base` decides which of the first ablations become part of every round-two variant.
`final` decides, factor by factor, the configuration for the 500M runs, and whether that
exact combination has already been trained.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "runs" / "bench"
REFERENCE = "wp-loop4"

# Round-two variants: stage name -> the settings it adds to the base. `wide` marks the
# variants built on eight active experts; `scripts/whitepaper.sh` builds them from this
# same table through `variants`.
WIDE = ["experts_per_token=8"]
# Without re-injection the prelude is trained only through the backprop window, so these
# variants fix the loop count at the window's length.
PLAIN = ['inject="none"', "residual_scale=0.5", "fixed_loops=true", "loop_count_mean=4.0", "bptt_passes=4"]
VARIANTS = {
    # The base alone: the control every other variant is read against. Its two settings were
    # trained apart in the ablations, never together.
    "wp-r2-base": [],
    "wp-r2-w8": WIDE,
    "wp-r2-soft": ['routing="soft"'],
    "wp-r2-plain4": WIDE + PLAIN,
    "wp-r2-plain2": WIDE + PLAIN + ["loop_count_mean=2.0", "loop_count_max=2", "bptt_passes=2"],
    "wp-r2-deep": WIDE + ["deep_supervision=0.5"],
    "wp-r2-sampled": WIDE + ['routing="sampled-top-k"', "router_noise=0.5"],
    "wp-r2-balance": WIDE + ['balance_over_passes="mean"'],
}
# Variants that drop re-injection do not take the state norm, which normalizes after it.
NO_STATE_NORM = {"wp-r2-plain4", "wp-r2-plain2"}
NO_LOOP = ["loop_count_mean=1.0", "loop_count_max=1", "bptt_passes=1", "fixed_loops=false"]


def loss(stage: str):
    """Best held-out loss over loop counts, or None when the stage has no report."""
    try:
        report = json.loads((BENCH / f"val-{stage}.json").read_text())
    except (OSError, ValueError):
        return None
    return min(report["loss"].values())


def curve(stage: str) -> dict:
    """In-training validation: step -> best loss over loop counts."""
    run = {"wp-500m-loop": "pretrain-500m"}.get(stage, stage)
    out = {}
    try:
        with open(ROOT / "runs" / run / "metrics.jsonl") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("val_loss"):
                    out[row["step"]] = min(row["val_loss"].values())
    except OSError:
        pass
    return out


def threshold() -> tuple[float, float]:
    """(T, d): d is the gap between two seeds of the no-loop model, T = max(0.03, 2d)."""
    first, second = loss("wp-noloop"), loss("wp-noloop-s7")
    gap = abs(first - second) if first is not None and second is not None else 0.0
    return max(0.03, 2 * gap), gap


def lead_holds(candidate: str, incumbent: str) -> bool:
    """The candidate leads at steps 1,000 and 1,500, and the lead has not halved."""
    ours, theirs = curve(candidate), curve(incumbent)
    try:
        early = theirs[1000] - ours[1000]
        late = theirs[1500] - ours[1500]
    except KeyError:
        return True  # a run without those steps (other schedule) is judged on the final loss
    return early > 0 and late > 0 and late >= 0.5 * early


def beats(candidate: str, incumbent: str, margin: float) -> bool:
    ours, theirs = loss(candidate), loss(incumbent)
    if ours is None or theirs is None:
        return False
    return ours <= theirs - margin and lead_holds(candidate, incumbent)


def base_overrides() -> tuple[list[str], list[str]]:
    """Settings every round-two variant starts from, and why."""
    notes, overrides = [], []
    reference = loss(REFERENCE)
    fixed, norm = loss("wp-abl-fixed4"), loss("wp-abl-statenorm")
    # A fixed loop count is kept unless it is clearly worse: it allows batched training.
    if fixed is not None and reference is not None and fixed <= reference + 0.03:
        overrides.append("fixed_loops=true")
        notes.append(f"fixed loops kept: {fixed:.3f} against {reference:.3f}")
    elif fixed is not None:
        notes.append(f"fixed loops dropped: {fixed:.3f} against {reference:.3f}")
    if beats("wp-abl-statenorm", REFERENCE, 0.03):
        overrides.append("state_norm=true")
        notes.append(f"state norm adopted: {norm:.3f} against {reference:.3f}")
    elif norm is not None:
        notes.append(f"state norm not adopted: {norm:.3f} against {reference:.3f}")
    return overrides, notes


RETEST = "wp-r2b-w8"


def plan():
    """What the base control decided for the variants trained after it, or None while the
    control has no result (docs/whitepaper.md, Section 4.6).

    `fixed`: the fixed loop count stays unless the control is more than 0.01 worse than
    state normalization alone. `wide`: eight active experts stay only if they lower the
    loss on the base in use. With the fixed count kept, that is the top-8 run against the
    control. With it dropped, the base has changed, so top-8 is trained again on the new
    base (`wp-r2b-w8`) and compared with state normalization alone; `width_pending` is
    true until that run has a result.
    """
    control, norm, wide = loss("wp-r2-base"), loss("wp-abl-statenorm"), loss("wp-r2-w8")
    if control is None:
        return None
    fixed = norm is None or control <= norm + 0.01
    if fixed:
        return {"fixed": True, "wide": wide is not None and wide < control, "width_pending": False}
    retest = loss(RETEST)
    return {"fixed": False, "wide": retest is not None and retest < norm, "width_pending": retest is None}


def original_overrides(stage: str, base: list[str]) -> list[str]:
    """A variant as first defined: the base plus its own settings."""
    kept = [item for item in base if not (stage in NO_STATE_NORM and item.startswith("state_norm"))]
    return merge(kept, VARIANTS[stage])


def planned_base(base: list[str]) -> list[str]:
    """The base the variants after the control start from."""
    decided = plan()
    if decided is None or decided["fixed"]:
        return base
    return [item for item in base if not item.startswith("fixed_loops")]


def variant_overrides(stage: str, base: list[str]) -> list[str]:
    """A variant's settings. The control and the top-8 run are as first defined; the rest
    follow what the control decided."""
    decided = plan()
    if decided is None or stage in ("wp-r2-base", "wp-r2-w8"):
        return original_overrides(stage, base)
    kept = [item for item in planned_base(base) if not (stage in NO_STATE_NORM and item.startswith("state_norm"))]
    own = [item for item in VARIANTS[stage] if decided["wide"] or item not in WIDE]
    return merge(kept, own)


def retest_overrides(base: list[str]) -> list[str]:
    """Top-8 on the base without the fixed loop count."""
    return merge(planned_base(base), WIDE)


def stage_name(stage: str, base: list[str]) -> str:
    """`wp-r2-X` while X is as first defined, and `wp-r2b-X` once the control changed it,
    so a run's name always says which settings it had."""
    if sorted(variant_overrides(stage, base)) == sorted(original_overrides(stage, base)):
        return stage
    return stage.replace("wp-r2-", "wp-r2b-", 1)


def merge(first: list[str], second: list[str]) -> list[str]:
    """`second` on top of `first`: a key in both takes the later value."""
    values = {}
    for item in first + second:
        key, _, value = item.partition("=")
        values[key] = value
    return [f"{key}={value}" for key, value in values.items()]


def final_choice(first_base: list[str]) -> tuple[list[str], str, list[str]]:
    """(settings for the long run, the stage that already has them or '', notes)."""
    margin, gap = threshold()
    notes = [f"threshold T = {margin:.3f} (seed gap {gap:.3f})"]
    decided = plan()
    if decided is not None:
        notes.append(f"after the control: fixed loops {'kept' if decided['fixed'] else 'dropped'}, "
                     f"{'8' if decided['wide'] else '2'} active experts in the later variants")
    base = planned_base(first_base)
    named = {stage: stage_name(stage, first_base) for stage in VARIANTS}
    # The incumbent is the best run made of base settings alone.
    trained_as = {
        "wp-loop4": [],
        "wp-abl-fixed4": ["fixed_loops=true"],
        "wp-abl-statenorm": ["state_norm=true"],
        "wp-r2-base": original_overrides("wp-r2-base", first_base),
    }
    incumbents = [stage for stage in trained_as if loss(stage) is not None]
    incumbent = min(incumbents, key=loss)
    chosen, extra = incumbent, []
    notes.append(f"start from {incumbent} at {loss(incumbent):.3f}")
    # Width: eight active experts cost nothing in training here, so any improvement counts.
    # The run on the base in use decides: the retest when the fixed count was dropped.
    width_run = RETEST if decided is not None and not decided["fixed"] else "wp-r2-w8"
    if loss(width_run) is not None and loss(width_run) < loss(incumbent):
        chosen, extra = width_run, list(WIDE)
        notes.append(f"top-8 adopted at {loss(width_run):.3f} ({width_run})")
    # Routing, recipe, deep supervision, balance: each must beat the current choice by T.
    def winners(stages):
        return [stage for stage in stages if beats(named[stage], chosen, margin)]

    def run_loss(stage):
        return loss(named[stage])

    routing = winners(("wp-r2-soft", "wp-r2-sampled"))
    recipe = winners(("wp-r2-plain4", "wp-r2-plain2"))
    singles = winners(("wp-r2-deep", "wp-r2-balance"))
    picked = []
    if routing:
        picked.append(min(routing, key=run_loss))
    if recipe:
        # Two loops are cheaper: prefer them unless four loops are better by T.
        four_better = "wp-r2-plain4" in recipe and beats(named["wp-r2-plain4"], named["wp-r2-plain2"], margin)
        if "wp-r2-plain2" in recipe and not four_better:
            picked.append("wp-r2-plain2")
        else:
            picked.append(min(recipe, key=run_loss))
    picked += singles
    for stage in picked:
        notes.append(f"{named[stage]} adopted at {run_loss(stage):.3f}")
    if not picked:
        if chosen == "wp-r2-w8":
            return original_overrides("wp-r2-w8", first_base), chosen, notes
        if chosen == RETEST:
            return retest_overrides(first_base), chosen, notes
        # The base may combine settings that were only ever trained apart.
        settings = merge(base, extra)
        same = sorted(settings) == sorted(trained_as[incumbent])
        if not same:
            notes.append(f"the base is not the incumbent's own settings: {' '.join(settings)}")
        return settings, incumbent if same else "", notes
    if len(picked) == 1:
        # One change: that variant was trained as it is.
        return variant_overrides(picked[0], first_base), named[picked[0]], notes
    # A variant's evidence is for all of its settings.
    settings = merge(base, extra)
    for stage in picked:
        settings = merge(settings, variant_overrides(stage, first_base))
        if stage in NO_STATE_NORM:
            settings = [item for item in settings if not item.startswith("state_norm")]
    notes.append("the chosen combination has not been trained: one more run")
    return settings, "", notes


# Rule 7: the learning-rate sweep of the two models that go to 500M tokens.
SWEEP_RATES = ["6e-4", "1.2e-3", "2.4e-3", "4.8e-3", "9.6e-3"]
SWEEP_FIRST = {"loop": "wp-abl-statenorm", "base": "wp-noloop"}  # the 6e-4 runs


def sweep_stage(model: str, rate: str) -> str:
    return SWEEP_FIRST[model] if rate == SWEEP_RATES[0] else f"wp-lr-{model}-{rate}"


def sweep_loss(model: str, rate: str):
    """Best held-out loss; infinity for a run that diverged; None for one not scored yet."""
    try:
        values = json.loads((BENCH / f"val-{sweep_stage(model, rate)}.json").read_text())["loss"].values()
    except (OSError, ValueError):
        return None
    # A loss that is not a number is written as null, or as NaN.
    finite = [value for value in values if isinstance(value, (int, float)) and math.isfinite(value)]
    return min(finite) if finite else math.inf


def sweep_next(model: str):
    """(next rate to train, None) while there is one, else (None, the best rate)."""
    scored = {}
    for index, rate in enumerate(SWEEP_RATES):
        needed = index <= 2 or min(scored, key=scored.get) == SWEEP_RATES[index - 1]
        if not needed:
            break
        value = sweep_loss(model, rate)
        if value is None:
            return rate, None
        scored[rate] = value
    return None, min(scored, key=scored.get)


# Rule 8: two checks between the sweep and the 500M runs.
HORIZON_FACTORS = [0.5, 1.0, 2.0, 4.0]


def choice(name: str) -> str:
    path = ROOT / "runs" / "whitepaper" / "choices.env"
    for line in path.read_text().splitlines() if path.exists() else []:
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip("'")
    return ""


def stage_loss(stage: str):
    """As sweep_loss, for any stage."""
    try:
        values = json.loads((BENCH / f"val-{stage}.json").read_text())["loss"].values()
    except (OSError, ValueError):
        return None
    finite = [value for value in values if isinstance(value, (int, float)) and math.isfinite(value)]
    return min(finite) if finite else math.inf


def horizon_next(best_rate: str):
    """(stage, rate) of the next short run, or (None, divisor of both 50M rates at 500M)."""
    scored = {}
    for factor in HORIZON_FACTORS:
        rate = f"{float(best_rate) * factor:.1e}"
        stage = f"wp-hz-{rate}"
        value = stage_loss(stage)
        if value is None:
            return stage, rate
        scored[factor] = value
    best = min(scored, key=scored.get)
    return None, "3" if best >= 2.0 and math.isfinite(scored[best]) else "1"


def beta2_choice(model: str, first_stage: str):
    """The stage still to run, or (None, beta2) once it has a result."""
    stage = f"wp-b2-{model}"
    value = stage_loss(stage)
    if value is None:
        return stage, None
    return None, "0.997" if value <= stage_loss(first_stage) - 0.02 else "0.95"


def read_base() -> list[str]:
    path = ROOT / "runs" / "whitepaper" / "choices.env"
    try:
        for line in path.read_text().splitlines():
            if line.startswith("R2_BASE="):
                value = line.split("=", 1)[1].strip().strip("'")
                return value.split() if value else []
    except OSError:
        pass
    return []


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "base":
        overrides, notes = base_overrides()
        print(f"R2_BASE='{' '.join(overrides)}'")
        print("# " + "; ".join(notes), file=sys.stderr)
    elif command == "variants":
        # stage, then its settings, one variant per line, for the shell to loop over.
        base = read_base()
        # The list grows as results land: the control first, then the width retest if the
        # control dropped the fixed loop count. The shell reads it again after every run.
        decided = plan()
        for stage in VARIANTS:
            if decided is None and stage not in ("wp-r2-base", "wp-r2-w8"):
                break
            if stage == "wp-r2-soft" and decided is not None and not decided["fixed"]:
                print(RETEST, " ".join(retest_overrides(base)))
                if decided["width_pending"]:
                    break
            print(stage_name(stage, base), " ".join(variant_overrides(stage, base)))
    elif command == "twin":
        # The no-loop twin of a settings list given as arguments.
        print(" ".join(merge(sys.argv[2:], NO_LOOP)))
    elif command == "sweep":
        # `run MODEL STAGE RATE` for the next run the rule needs, or `best MODEL STAGE RATE`.
        model = sys.argv[2]
        rate, best = sweep_next(model)
        print("run" if best is None else "best", model, sweep_stage(model, best or rate), best or rate)
    elif command == "horizon":
        stage, answer = horizon_next(choice("SWEEP_BASE_LR"))
        print("run" if stage else "best", stage or "-", answer)
    elif command == "beta2":
        model = sys.argv[2]
        stage, answer = beta2_choice(model, choice(f"SWEEP_{model.upper()}_STAGE"))
        print("run" if stage else "best", stage or "-", answer or "-")
    elif command == "final":
        settings, stage, notes = final_choice(read_base())
        print(f"R2_SETTINGS='{' '.join(settings)}'")
        print(f"R2_TRAINED={stage}")
        print("# " + "; ".join(notes), file=sys.stderr)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
