"""Export the public, reproducible portion of completed OCELOT experiments."""
import csv
import os
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('OCELOT_RUN_SOURCE', HERE.parent)).resolve()
EXP = ROOT / 'experiments'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False))


def export(out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ('index.html', 'app.js', 'style.css'):
        shutil.copyfile(HERE / name, out / name)
    report = HERE.parent / 'reports' / 'OCELOT 四条自主研究线实验报告.html'
    if report.exists():
        dest = out / 'reports'
        dest.mkdir(exist_ok=True)
        repo = 'https://github.com/leo0302git/ocelot-research-loop/blob/main/'
        (dest / 'index.html').write_text(report.read_text().replace('href="../proposal.pdf"', f'href="{repo}proposal.pdf"')
                                         .replace('href="../references/', f'href="{repo}references/'))
    (out / '.nojekyll').touch()
    tests = {r['run']: float(r['test_mF1']) for r in csv.DictReader((EXP / 'interim_test_v2/summary.csv').open())}
    rows, states = [], {}
    for line, folder, statefile in [('v2', EXP/'runs', EXP/'state_v2.json'), ('v3', EXP/'v3/runs', EXP/'v3/state.json'),
                                    ('opus', EXP/'opus/runs', EXP/'opus/state.json'),
                                    ('fable', EXP/'fable/runs', EXP/'fable/state.json')]:
        state = read(statefile)
        runs = sorted(folder.glob(line+'-run-*'))
        if not runs:
            continue
        states[line] = {'selected': Path(state['best_run']).name if state else None,
                        'iteration': state.get('iteration')}
        for run in runs:
            num = int(run.name.split('-')[2])
            decision = read(run/'decision.json')
            metrics = read(run/'metrics.json') or read(run/'screen_metrics.json')
            if not (decision or (num == 0 and metrics)) or num > state.get('iteration', -1):
                continue
            agent = read(run/'agent.json')
            stage = metrics.get('stage', 'failed')
            test = tests.get(run.name) if line == 'v2' else read(run/'test_score.json').get('mF1')
            score = metrics.get('scores', {}).get('mF1')
            row = dict(id=run.name, line=line, num=num, stage=stage, val=score, test=test,
                       bc=metrics.get('scores',{}).get('BC',{}).get('f1'),
                       tc=metrics.get('scores',{}).get('TC',{}).get('f1'),
                       accepted=bool(decision.get('accepted') or num == 0),
                       **{k:agent.get('answer', {}).get(k, '') for k in ('hypothesis','change','expected_effect')})
            if not num:
                row.update(change='同一初始配置，使用冻结的 MUSE 预训练编码器并重新训练检测器，建立本线的比较起点。', hypothesis='测量后续改动共同使用的基线。')
            rows.append(row)
            dest = out/'audit'/run.name
            dest.mkdir(parents=True, exist_ok=True)
            for name in ('model.py','config.json'):
                path = run/'candidate'/name
                if path.exists():
                    shutil.copyfile(path, dest/name)
            evidence = dict(row, metrics=metrics, usage=agent.get('usage',{}),
                            validation_cases=read(run/('val_cases.json' if stage=='full' else 'screen_val_cases.json')),
                            screen_score=decision.get('screen_score'), model_agent=agent.get('model'))
            if (run/'train.log').exists():
                evidence['training_log']=[s for s in (run/'train.log').read_text(errors='replace').splitlines()
                                          if re.fullmatch(r'(epoch |resuming after epoch |val mF1=)[\w./ =+-]+',s)]
            write(dest/'record.json',evidence)
        latest = runs[-1]
        logfile = latest/'train.log'
        epochs = re.findall(r'^epoch (\d+/\d+)', logfile.read_text(errors='replace'), re.M) if logfile.exists() else []
        states[line].update(latest=latest.name, epoch=epochs[-1] if epochs else None)
        if int(latest.name.split('-')[2]) > state.get('iteration', -1):
            states[line]['latest_change'] = read(latest/'agent.json').get('answer', {}).get('change', '')
    public={'states':states,'runs':rows}
    stamp=out/'results.json'
    previous=read(stamp)
    previous.pop('updated',None)
    if previous != public:
        write(stamp, dict(public,updated=datetime.now().astimezone().isoformat(timespec='minutes')))
    with (out/'results.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','stage','accepted','val','test','change'],extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    # Inspect only the public allowlist; never copy raw agent transcripts or environment files.
    secret = (ROOT/'.secrets/apikey')
    key = secret.read_bytes().strip() if secret.is_file() else b''
    for path in [stamp, out/'results.csv', *(out/'audit').rglob('*')]:
        if path.is_file():
            blob = path.read_bytes()
            if (key and key in blob) or re.search(rb'sk-[A-Za-z0-9_-]{24,}', blob):
                raise ValueError(f'Credential detected in public export: {path.name}')
    print(f'{len(rows)} completed records')


if __name__=='__main__':
    export(Path(sys.argv[1]))
