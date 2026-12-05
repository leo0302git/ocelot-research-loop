"""Start the resumable research loop as a one-shot macOS LaunchAgent."""

import argparse
import os
import plistlib
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/runs"
DOMAIN = f"gui/{os.getuid()}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()
    label = "ai.ocelot.research.v2" if args.series == "v2" else "ai.ocelot.research"
    services = subprocess.check_output(["launchctl", "list"], text=True)
    for line in services.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2] == label:
            if fields[0] != "-":
                raise SystemExit("Research loop is already running.")
            subprocess.run(["launchctl", "bootout", f"{DOMAIN}/{label}"], check=True)
            break
    RUNS.mkdir(parents=True, exist_ok=True)
    loop_args = ["--iterations", "100", "--hours", "24", "--budget-yuan", "1000",
                 "--yuan-per-million", "36", "--target-score", "0.73"]
    if args.series == "v2":
        loop_args = ["--series", "v2", "--iterations", "200", "--hours", "72",
                     "--budget-yuan", "1000", "--target-score", "0.75",
                     "--screen-epochs", "8", "--screen-margin", "0.015",
                     "--agent-timeout", "900"]
    job = {
        "Label": label,
        "ProgramArguments": ["/usr/bin/caffeinate", "-i", str(ROOT / ".venv/bin/python"),
                             str(ROOT / "research/loop.py"), *loop_args],
        "WorkingDirectory": str(ROOT),
        "EnvironmentVariables": {"PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/bin:/bin")},
        "RunAtLoad": True,
        "KeepAlive": False,
        "StandardOutPath": str(RUNS / ("loop_v2.log" if args.series == "v2" else "loop.log")),
        "StandardErrorPath": str(RUNS / ("loop_v2.err" if args.series == "v2" else "loop.err")),
    }
    path = RUNS / f"{label}.plist"
    path.write_bytes(plistlib.dumps(job))
    subprocess.run(["launchctl", "bootstrap", DOMAIN, str(path)], check=True)
    print(f"Started {label}; logs: {job['StandardOutPath']}")


if __name__ == "__main__":
    main()
