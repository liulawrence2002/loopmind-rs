#!/usr/bin/env python3
"""Checks of scripts/whitepaper_select.py with stand-in results. Run: python3 scripts/test_whitepaper_select.py

No run directory is read: `loss` and `curve` are replaced, so each case states the results
it assumes and the choice the rules in docs/whitepaper.md, Section 4.6, must then make.
"""

import contextlib
import importlib.util
import io
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("select", Path(__file__).with_name("whitepaper_select.py"))
select = importlib.util.module_from_spec(spec)
spec.loader.exec_module(select)

BASE = ["fixed_loops=true", "state_norm=true"]
# The first results: the ablations, two no-loop seeds, the top-8 run.
FIRST = {
    "wp-loop4": 4.200, "wp-noloop": 4.138, "wp-noloop-s7": 4.141,
    "wp-abl-statenorm": 4.089, "wp-abl-fixed4": 4.165, "wp-r2-w8": 4.141,
}


def given(losses: dict, leads: bool = True):
    """Stand in `losses` for the reports. Every run's lead over another holds late in
    training when `leads`, and never when not."""
    results = {**FIRST, **losses}
    select.loss = results.get
    # A run's curve sits at its final loss, so a better run leads at both steps; with
    # `leads` off no run has a curve point at step 1,500 below any other.
    select.curve = lambda stage: (
        {1000: results[stage] + 0.2, 1500: results[stage]} if leads and stage in results
        else {1000: 9.0, 1500: 9.0}
    )


def names() -> list[str]:
    return [select.stage_name(stage, BASE) for stage in select.VARIANTS]


def settings(stage: str) -> set[str]:
    return set(select.variant_overrides(stage, BASE))


def listed() -> list[str]:
    """The stage names the `variants` command prints, in order."""
    out = io.StringIO()
    sys.argv = ["whitepaper_select.py", "variants"]
    select.read_base = lambda: BASE
    with contextlib.redirect_stdout(out):
        select.main()
    return [line.split()[0] for line in out.getvalue().splitlines()]


def test_the_list_grows_as_the_control_and_the_retest_land():
    given({})
    assert select.plan() is None
    assert listed() == ["wp-r2-base", "wp-r2-w8"]
    assert select.variant_overrides("wp-r2-w8", BASE) == BASE + ["experts_per_token=8"]
    given({"wp-r2-base": 4.205})
    assert listed() == ["wp-r2-base", "wp-r2-w8", "wp-r2b-w8"]
    given({"wp-r2-base": 4.205, "wp-r2b-w8": 4.120})
    assert listed() == ["wp-r2-base", "wp-r2-w8", "wp-r2b-w8", "wp-r2b-soft", "wp-r2b-plain4",
                        "wp-r2b-plain2", "wp-r2b-deep", "wp-r2b-sampled", "wp-r2b-balance"]
    given({"wp-r2-base": 4.095})
    assert listed()[:3] == ["wp-r2-base", "wp-r2-w8", "wp-r2-soft"] and "wp-r2b-w8" not in listed()


def test_a_control_within_tolerance_keeps_fixed_loops_and_tests_width_against_itself():
    given({"wp-r2-base": 4.095})
    assert select.plan() == {"fixed": True, "wide": False, "width_pending": False}
    assert select.stage_name("wp-r2-soft", BASE) == "wp-r2-soft"
    assert settings("wp-r2-deep") == {"fixed_loops=true", "state_norm=true", "deep_supervision=0.5"}
    assert select.stage_name("wp-r2-deep", BASE) == "wp-r2b-deep"
    given({"wp-r2-base": 4.095, "wp-r2-w8": 4.050})
    assert select.plan()["wide"]
    assert select.stage_name("wp-r2-deep", BASE) == "wp-r2-deep"


def test_a_worse_control_drops_fixed_loops_and_waits_for_the_width_retest():
    given({"wp-r2-base": 4.205})
    assert select.plan() == {"fixed": False, "wide": False, "width_pending": True}
    assert select.retest_overrides(BASE) == ["state_norm=true", "experts_per_token=8"]
    # The control and the first top-8 run keep the settings they were trained with.
    assert settings("wp-r2-base") == set(BASE)
    assert settings("wp-r2-w8") == set(BASE) | {"experts_per_token=8"}


def test_the_retest_decides_the_width_of_the_later_variants():
    given({"wp-r2-base": 4.205, "wp-r2b-w8": 4.120})
    assert select.plan() == {"fixed": False, "wide": False, "width_pending": False}
    assert settings("wp-r2-soft") == {"state_norm=true", 'routing="soft"'}
    assert settings("wp-r2-deep") == {"state_norm=true", "deep_supervision=0.5"}
    # The plain recipes keep the fixed count they need, and never the state norm.
    assert "fixed_loops=true" in settings("wp-r2-plain2")
    assert "state_norm=true" not in settings("wp-r2-plain2")
    assert "experts_per_token=8" not in settings("wp-r2-plain4")
    assert all(name.startswith("wp-r2b-") for name in names()[2:])

    given({"wp-r2-base": 4.205, "wp-r2b-w8": 4.050})
    assert select.plan()["wide"]
    assert settings("wp-r2-deep") == {"state_norm=true", "experts_per_token=8", "deep_supervision=0.5"}
    # Unchanged from their first definition, so they keep their first names.
    assert select.stage_name("wp-r2-plain4", BASE) == "wp-r2-plain4"


def test_with_no_winner_the_long_run_is_the_best_trained_base():
    given({"wp-r2-base": 4.205, "wp-r2b-w8": 4.120, "wp-r2b-soft": 4.080, "wp-r2b-deep": 4.100})
    chosen, stage, _ = select.final_choice(BASE)
    # Soft leads by 0.009, under the threshold of 0.03.
    assert (chosen, stage) == (["state_norm=true"], "wp-abl-statenorm")


def test_width_is_adopted_on_any_lead_and_other_changes_only_past_the_threshold():
    given({"wp-r2-base": 4.205, "wp-r2b-w8": 4.085})
    chosen, stage, _ = select.final_choice(BASE)
    assert (set(chosen), stage) == ({"state_norm=true", "experts_per_token=8"}, "wp-r2b-w8")

    given({"wp-r2-base": 4.205, "wp-r2b-w8": 4.085, "wp-r2b-deep": 4.050})
    chosen, stage, _ = select.final_choice(BASE)
    assert stage == "wp-r2b-deep"
    assert set(chosen) == {"state_norm=true", "experts_per_token=8", "deep_supervision=0.5"}

    given({"wp-r2-base": 4.205, "wp-r2b-w8": 4.085, "wp-r2b-deep": 4.060})
    assert select.final_choice(BASE)[1] == "wp-r2b-w8"  # 0.025 is not enough


def test_a_lead_that_does_not_hold_late_in_training_is_not_adopted():
    given({"wp-r2-base": 4.205, "wp-r2b-w8": 4.120, "wp-r2b-soft": 4.000}, leads=False)
    assert select.final_choice(BASE)[1] == "wp-abl-statenorm"


def test_two_winners_make_a_combination_that_needs_its_own_run():
    given({"wp-r2-base": 4.205, "wp-r2b-w8": 4.120, "wp-r2b-soft": 4.020, "wp-r2b-deep": 4.030})
    chosen, stage, _ = select.final_choice(BASE)
    assert stage == ""
    assert set(chosen) == {"state_norm=true", 'routing="soft"', "deep_supervision=0.5"}


def test_two_plain_loops_are_preferred_unless_four_are_better_by_the_threshold():
    results = {"wp-r2-base": 4.205, "wp-r2b-w8": 4.120, "wp-r2b-plain4": 4.030, "wp-r2b-plain2": 4.040}
    given(results)
    assert select.final_choice(BASE)[1] == "wp-r2b-plain2"
    given({**results, "wp-r2b-plain4": 4.000})
    assert select.final_choice(BASE)[1] == "wp-r2b-plain4"


def test_the_no_loop_twin_runs_once_with_a_variable_count():
    twin = select.merge(BASE + ["experts_per_token=8"], select.NO_LOOP)
    assert "fixed_loops=false" in twin and "loop_count_max=1" in twin and "state_norm=true" in twin


def sweep(losses):
    """The rates rule 7 trains, in order, and the one it picks, given each rate's loss."""
    scored = {"6e-4": losses["6e-4"]}
    select.sweep_loss = lambda model, rate: scored.get(rate)
    ran = []
    while True:
        rate, best = select.sweep_next("loop")
        if best is not None:
            return ran, best
        ran.append(rate)
        scored[rate] = losses[rate]


def test_the_sweep_always_trains_two_more_rates_and_stops_when_the_best_is_inside():
    assert sweep({"6e-4": 4.1, "1.2e-3": 3.9, "2.4e-3": 4.0}) == (["1.2e-3", "2.4e-3"], "1.2e-3")
    assert sweep({"6e-4": 3.8, "1.2e-3": 3.9, "2.4e-3": 4.0}) == (["1.2e-3", "2.4e-3"], "6e-4")


def test_the_sweep_goes_on_while_the_best_rate_is_the_highest_tried():
    up = {"6e-4": 4.1, "1.2e-3": 3.9, "2.4e-3": 3.7, "4.8e-3": 3.6, "9.6e-3": 3.5}
    assert sweep(up) == (["1.2e-3", "2.4e-3", "4.8e-3", "9.6e-3"], "9.6e-3")
    assert sweep({**up, "4.8e-3": 3.8}) == (["1.2e-3", "2.4e-3", "4.8e-3"], "2.4e-3")


def test_a_diverged_run_is_the_worst_and_never_the_best():
    worst = float("inf")
    assert sweep({"6e-4": 4.1, "1.2e-3": 3.9, "2.4e-3": worst}) == (["1.2e-3", "2.4e-3"], "1.2e-3")
    assert sweep({"6e-4": 4.1, "1.2e-3": worst, "2.4e-3": worst})[1] == "6e-4"


def test_a_diverged_or_missing_report_is_told_apart(tmp=None):
    import tempfile
    spec.loader.exec_module(select)
    with tempfile.TemporaryDirectory() as folder:
        select.BENCH = Path(folder)
        for rate, text in (("1.2e-3", '{"loss": {"r1": null}}'), ("2.4e-3", '{"loss": {"r1": NaN, "r4": 3.5}}')):
            (Path(folder) / f"val-wp-lr-loop-{rate}.json").write_text(text)
        assert select.sweep_loss("loop", "1.2e-3") == float("inf")
        assert select.sweep_loss("loop", "2.4e-3") == 3.5
        assert select.sweep_loss("loop", "4.8e-3") is None
    spec.loader.exec_module(select)


def horizon(losses):
    """Rule 8's length check at a 50M best rate of 1.2e-3, given the loss at each rate."""
    scored = {}
    select.stage_loss = scored.get
    ran = []
    while True:
        stage, answer = select.horizon_next("1.2e-3")
        if stage is None:
            return ran, answer
        ran.append(answer)
        scored[stage] = losses[answer]


def test_the_length_check_trains_four_rates_and_divides_only_if_a_doubling_wins():
    rates = ["6.0e-04", "1.2e-03", "2.4e-03", "4.8e-03"]
    assert horizon(dict(zip(rates, [5.0, 4.9, 4.8, 4.95]))) == (rates, "3")
    assert horizon(dict(zip(rates, [5.0, 4.9, 4.8, 4.7])))[1] == "3"
    assert horizon(dict(zip(rates, [5.0, 4.8, 4.9, 5.1])))[1] == "1"
    assert horizon(dict(zip(rates, [4.7, 4.8, 4.9, 5.1])))[1] == "1"
    worst = float("inf")
    assert horizon(dict(zip(rates, [worst] * 4)))[1] == "1"


def test_beta2_is_adopted_only_past_its_threshold_and_never_when_the_run_diverged():
    for value, want in ((3.97, "0.997"), (3.98, "0.997"), (3.981, "0.95"), (4.1, "0.95"), (float("inf"), "0.95")):
        select.stage_loss = {"wp-b2-loop": value, "first": 4.0}.get
        assert select.beta2_choice("loop", "first") == (None, want), value
    select.stage_loss = {"first": 4.0}.get
    assert select.beta2_choice("loop", "first") == ("wp-b2-loop", None)
    spec.loader.exec_module(select)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"{len(tests)} tests passed")
