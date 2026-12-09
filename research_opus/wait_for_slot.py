"""Launch the Opus batch once one original research slot becomes available."""
from pathlib import Path
import os
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
labels = {'ai.ocelot.research.v2', 'ai.ocelot.research.v3'}
print('Queued: waiting for one existing research line to finish and AC power.', flush=True)
while True:
    rows = (line.split() for line in subprocess.check_output(['launchctl','list'],text=True).splitlines())
    active = {r[2] for r in rows if len(r)==3 and r[0].isdigit()}
    if not labels.issubset(active) and 'AC Power' in subprocess.check_output(['pmset','-g','batt'],text=True):
        break
    time.sleep(60)
print('Slot available: starting fresh baseline or resuming Opus state.', flush=True)
os.execl('/usr/bin/caffeinate','caffeinate','-i',sys.executable,str(here/'loop.py'),'--continuous','--target-score','0.75','--budget-yuan','1000')
