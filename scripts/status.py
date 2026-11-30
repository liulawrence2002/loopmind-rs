#!/usr/bin/env python3
"""One-screen status: the whitepaper pipeline, its results so far, CPU study jobs, and the GPU.

    python3 scripts/status.py          # or: scripts/status.py

Reads only files and process lists. It starts and stops nothing.
"""

import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WP = ROOT / "runs" / "whitepaper"
STUDY = ROOT / "runs" / "study"
JOBS = ROOT / "runs" / "jobs"


def sh(*args: str) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def processes(pattern: str) -> list[tuple[str, str]]:
    """(pid, command line) of processes whose command line matches `pattern`."""
    found = []
    for line in sh("pgrep", "-af", pattern).splitlines():
        pid, _, command = line.partition(" ")
        if "pgrep" not in command and "status.py" not in command:
            found.append((pid, command))
    return found


def stopped(pid: str) -> bool:
    """Whether the process is stopped (the thermal guard pauses study jobs with SIGSTOP)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "T"
    except (OSError, IndexError):
        return False


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def last_lines(path: Path, count: int = 1) -> list[str]:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 20000))
            return handle.read().decode(errors="replace").splitlines()[-count:]
    except OSError:
        return []


def age(path: Path) -> str:
    try:
        seconds = time.time() - path.stat().st_mtime
    except OSError:
        return "?"
    if seconds < 90:
        return f"{seconds:.0f}s ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min ago"
    return f"{seconds / 3600:.1f} h ago"


def duration(seconds: float) -> str:
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def training_progress(run: Path) -> str:
    """Step, total, speed, and time left for the run in `run`, from its log and metrics."""
    schedule = None
    try:
        with open(run / "train.log", errors="replace") as handle:
            for line in handle:
                match = re.search(r"schedule (\d+) steps", line)
                if match:
                    schedule = int(match.group(1))
                if line.startswith(("step", "sft")) and schedule:
                    break
    except OSError:
        return "no train.log yet"
    rows = []
    for line in last_lines(run / "metrics.jsonl", 60):
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    if not rows:
        return "starting"
    step = rows[-1]["step"]
    speeds = [row["tokens_per_sec"] for row in rows if row.get("tokens_per_sec")]
    # Tokens per step: stated by SFT rows, and the growth of tokens_seen for pretrain rows.
    per_step = []
    for before, row in zip(rows, rows[1:]):
        tokens = row.get("tokens") or (row.get("tokens_seen", 0) - before.get("tokens_seen", 0))
        if tokens > 0 and row.get("tokens_per_sec"):
            per_step.append(tokens / row["tokens_per_sec"])
    text = f"step {step:,}"
    if schedule:
        text += f" of {schedule:,} ({100 * step / schedule:.0f}%)"
    if speeds:
        text += f", {sum(speeds) / len(speeds):,.0f} tokens/s"
    if schedule and per_step:
        text += f", about {duration((schedule - step) * sum(per_step) / len(per_step))} of training left"
    val = next((row["val_loss"] for row in reversed(rows) if row.get("val_loss")), None)
    if val:
        best = min(val, key=val.get)
        text += f"; last validation loss {val[best]:.3f} at {best}"
    return text


def pipeline() -> None:
    print("== Whitepaper pipeline ==")
    paused = ROOT / "runs" / "PAUSED"
    if paused.exists():
        print(f"PAUSED ON PURPOSE: {paused.read_text().strip()}. Start again with scripts/resume_all.sh; do not restart parts by hand.")
    running = processes(r"^bash scripts/whitepaper.sh")
    status = (WP / "STATUS").read_text().strip() if (WP / "STATUS").exists() else "no STATUS file"
    print(("running" if running else "NOT RUNNING") + f": {status}")
    match = re.search(r"training (\S+): \w+ --config (\S+)", status)
    if match:
        config = ROOT / match.group(2)
        try:
            run_dir = re.search(r'^run_dir = "(.*)"', config.read_text(), re.M).group(1)
            print(f"  {match.group(1)}: {training_progress(ROOT / run_dir)}")
        except (OSError, AttributeError):
            pass
    elif "benchmarks" in status:
        lines = last_lines(WP / "bench.log", 1)
        if lines:
            print(f"  last: {lines[0][:110]} ({age(WP / 'bench.log')})")
    choices = WP / "choices.env"
    if choices.exists():
        print("  choices: " + ", ".join(choices.read_text().split()))
    done = sorted(path.stem for path in WP.glob("*.done"))
    trained = [name for name in done if not name.startswith(("bench-", "val-", "eval-"))]
    print(f"  stages done: {len(done)} markers; trained: {', '.join(trained) or 'none'}")
    for line in last_lines(WP / "pipeline.log", 3):
        print(f"  log: {line[:150]}")


def results() -> None:
    reports = sorted((ROOT / "runs" / "bench").glob("val-*.json"), key=lambda path: path.stat().st_mtime)
    if not reports:
        return
    print("\n== Held-out loss so far (lower is better) ==")
    for path in reports:
        report = read_json(path)
        if not report:
            continue
        loss = {key: value for key, value in report["loss"].items() if isinstance(value, (int, float))}
        if not loss:
            print(f"  {path.stem.removeprefix('val-'):18s} diverged")
            continue
        best = min(loss, key=loss.get)
        by_r = "  ".join(f"{key} {value:.3f}" for key, value in sorted(loss.items(), key=lambda kv: int(kv[0][1:])))
        bench = read_json(path.with_name(path.name.removeprefix("val-")))
        blimp = ""
        if bench and "blimp" in bench["tasks"]:
            scores = bench["tasks"]["blimp"]
            key = best if best in scores else next(iter(scores))
            blimp = f"  BLiMP {100 * scores[key]['acc']:.1f}%"
        print(f"  {path.stem.removeprefix('val-'):18s} best {loss[best]:.3f} at {best:4s}{blimp}   [{by_r}]")
    print(f"  full tables: {WP.relative_to(ROOT)}/results.md ({age(WP / 'results.md')})")


def gpu() -> None:
    line = sh("nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
              "--format=csv,noheader").strip()
    if line:
        print(f"\n== GPU ==\n  {line}")


def study() -> None:
    print("\n== CPU study jobs ==")
    running = processes(r"(target-study/release/(loopmind|loopmind-lab) |runs/study/queue|scripts/jobs\.sh work)")
    if not running:
        print("  none running")
    for pid, command in running:
        out = re.search(r"--out (\S+)\.json", command)
        note = ""
        if out:
            log = ROOT / (out.group(1) + ".log")
            lines = last_lines(log, 1)
            if lines:
                note = f"\n      last: {lines[0][:120]} ({age(log)})"
        print(f"  [{pid}] {'PAUSED, not running: ' if stopped(pid) else ''}{command[:110]}{note}")
    if JOBS.exists():
        counts = {state: len(list((JOBS / state).glob("*.sh"))) for state in ("pending", "running", "done", "failed")}
        print("  job queue: " + ", ".join(f"{count} {state}" for state, count in counts.items()))
    guard = last_lines(JOBS / "thermal.log", 1)
    if guard:
        running = "running" if processes(r"scripts/thermal_guard\.sh run") else "NOT running"
        print(f"  thermal guard {running}; last: {guard[0][4:110]}")
    reports = sorted(STUDY.glob("*.md"), key=lambda path: path.stat().st_mtime, reverse=True)
    if reports:
        print("  reports, newest first:")
        for path in reports[:10]:
            print(f"    {path.relative_to(ROOT)}  ({age(path)})")


def main() -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"))
    pipeline()
    results()
    gpu()
    study()
    load = sh("uptime").strip().split("load average:")[-1].strip()
    print(f"\n== CPU load == {load} (of {sh('nproc').strip()} cores)")


if __name__ == "__main__":
    main()
