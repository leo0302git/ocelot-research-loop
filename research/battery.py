"""Pause a macOS training supervisor on battery power at or below 5%."""
import os
import re
import signal
import subprocess
import threading
import time


def low_battery(report):
    lines = report.splitlines()
    if lines and "'AC Power'" in lines[0]:
        return False
    if lines and "'Battery Power'" in lines[0]:
        level = re.search(r"(\d{1,3})%", "\n".join(lines[1:]))
        if level and int(level[1]) <= 100:
            return int(level[1]) <= 5
    raise ValueError("unrecognized pmset battery status")


def check():
    return low_battery(subprocess.check_output(
        ["/usr/bin/pmset", "-g", "batt"], text=True, timeout=5))


def start_guard():
    message = "Battery at or below 5% on battery power; pausing."
    if check():
        print(message, flush=True)
        raise SystemExit(0)
    # Interrupt the active subprocess wait so its normal cleanup runs mid-epoch.
    signal.signal(signal.SIGINT, signal.default_int_handler)

    def monitor():
        while True:
            time.sleep(10)
            try:
                low = check()
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                print(f"Battery check unavailable; retrying: {error}", flush=True)
                continue
            if low:
                print(message, flush=True)
                os.kill(os.getpid(), signal.SIGINT)
                return

    threading.Thread(target=monitor, name="battery-monitor", daemon=True).start()
