"""Start the independent v3 research loop as a resumable macOS LaunchAgent."""

import os
import plistlib
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LABEL = "ai.ocelot.research.v3"
DOMAIN = f"gui/{os.getuid()}"
OUT = ROOT / "experiments/v3"


def main():
    for line in subprocess.check_output(["launchctl", "list"], text=True).splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2] == LABEL:
            if fields[0] != "-":
                raise SystemExit("v3 research loop is already running")
            subprocess.run(["launchctl", "bootout", f"{DOMAIN}/{LABEL}"], check=True)
            break
    OUT.mkdir(parents=True, exist_ok=True)
    job = {
        "Label": LABEL,
        "ProgramArguments": ["/usr/bin/caffeinate", "-i", str(ROOT / ".venv/bin/python"),
                             str(ROOT / "research_v3/loop.py"), "--iterations", "200",
                             "--hours", "72", "--budget-yuan", "1000", "--target-score", "0.75"],
        "WorkingDirectory": str(ROOT),
        "EnvironmentVariables": {"PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/bin:/bin")},
        "RunAtLoad": True,
        "KeepAlive": False,
        "StandardOutPath": str(OUT / "loop.log"),
        "StandardErrorPath": str(OUT / "loop.err"),
    }
    path = OUT / f"{LABEL}.plist"
    path.write_bytes(plistlib.dumps(job))
    subprocess.run(["launchctl", "bootstrap", DOMAIN, str(path)], check=True)
    print(f"started {LABEL}: {job['StandardOutPath']}")


if __name__ == "__main__":
    main()
