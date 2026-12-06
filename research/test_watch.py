"""Score completed v2 runs on test without changing the research loop."""

import csv
import json
import subprocess
import time
from pathlib import Path

from battery import start_guard


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/runs"
RESULTS = ROOT / "experiments/interim_test_v2"
PYTHON = ROOT / ".venv/bin/python"
LABEL = "ai.ocelot.research.v2"


def completed_runs():
    for run in sorted(RUNS.glob("v2-run-*"), reverse=True):
        if not (run.name.endswith("baseline") or (run / "decision.json").exists()):
            continue
        if not (run / "model.pt").exists():
            continue
        metrics = run / "metrics.json"
        if not metrics.exists():
            metrics = run / "screen_metrics.json"
        if metrics.exists():
            yield run, metrics


def write_summary():
    rows = []
    for run, metrics_path in completed_runs():
        result_path = RESULTS / run.name.removeprefix("v2-") / "metrics_test.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        val = json.loads(metrics_path.read_text())
        rows.append({"run": run.name, "stage": val["stage"],
                     "val_mF1": val["scores"]["mF1"], "test_mF1": result["scores"]["mF1"],
                     "test_BC_F1": result["scores"]["BC"]["f1"],
                     "test_TC_F1": result["scores"]["TC"]["f1"],
                     "threshold_from_val": result["threshold_from_validation"]})
    summary = RESULTS / "summary.csv"
    temporary = summary.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=("run", "stage", "val_mF1", "test_mF1",
                                                   "test_BC_F1", "test_TC_F1", "threshold_from_val"))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["run"]))
    temporary.replace(summary)
    return len(rows)


def research_running():
    for line in subprocess.check_output(["launchctl", "list"], text=True).splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2] == LABEL:
            return fields[0] != "-"
    return False


def main():
    start_guard()
    RESULTS.mkdir(parents=True, exist_ok=True)
    failed = set()
    while True:
        for run, _ in completed_runs():
            result = RESULTS / run.name.removeprefix("v2-") / "metrics_test.json"
            if result.exists() or run.name in failed:
                continue
            command = [str(PYTHON), str(ROOT / "research/final_eval.py"),
                       "--run-dir", str(run), "--output-dir", str(result.parent), "--device", "cpu"]
            try:
                outcome = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=3600)
                print(f"{run.name}: {outcome.stdout.strip()} {outcome.stderr.strip()}", flush=True)
                if outcome.returncode:
                    failed.add(run.name)
            except subprocess.TimeoutExpired:
                failed.add(run.name)
                print(f"{run.name}: test evaluation timed out", flush=True)
            print(f"scored {write_summary()} runs", flush=True)
        if not research_running():
            print("research loop stopped; test watcher finished", flush=True)
            break
        time.sleep(30)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Paused.", flush=True)
