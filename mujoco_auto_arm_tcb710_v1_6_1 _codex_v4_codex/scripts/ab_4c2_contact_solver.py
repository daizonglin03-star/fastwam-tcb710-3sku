#!/usr/bin/env python3
"""Run the SAME PickPlaceCan scenario under three controlled solver profiles.

Use on the user's native MuJoCo 3.16 workstation. Every run writes a complete
independent Episode, stdout log and a JSON/CSV comparative report. No case
is interpreted as a success unless the actual task returns success.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from autoarm.contact_profiles import CONTACT_PROFILES


def parse_test_lift(log_text):
    candidates = [line for line in log_text.splitlines() if '[GRASP TEST LIFT]' in line]
    if not candidates:
        return {}
    line = candidates[-1]
    result = {}
    for name in ('eef_dz_mm', 'can_dz_mm', 'slip_mm', 'max_slip_mm', 'abort', 'success'):
        m = re.search(r'\b'+name+r'=\s*([^\s]+)', line)
        if not m:
            continue
        if name in ('abort','success'):
            result['trial_'+name]=m.group(1)
        else:
            try:result['trial_'+name]=float(m.group(1))
            except ValueError: pass
    return result


def summary_from_episode(root, profile, log_text, returncode):
    row = {'profile':profile, 'return_code':returncode}
    path = root / 'episode_summary.json'
    if path.exists():
        summary = json.loads(path.read_text(encoding='utf-8'))
        recorded = summary.get('config', {}).get('simulation', {}).get('contact_profile')
        if recorded != profile:
            raise RuntimeError('Saved Episode contact profile mismatch: expected %s, found %s' % (profile, recorded))
        row['status']=summary.get('status')
        row['task_success']=bool(summary.get('success'))
        row['control_steps']=summary.get('control_steps')
        row['skills']=','.join('%s:%s' % (s['name'], bool(s.get('success')))
                               for s in summary.get('skill_results', []))
    else:
        row['status']='no_episode_summary'
        row['task_success']=False
    row.update(parse_test_lift(log_text))
    return row


def run(base_dir, config, *, profiles=CONTACT_PROFILES):
    base_dir = Path(base_dir).expanduser().resolve()
    config = Path(config).expanduser().resolve()
    if not config.is_file():
        raise FileNotFoundError('Missing config: %s' % config)
    if base_dir.exists():
        raise FileExistsError('A/B output directory already exists: %s' % base_dir)
    base_dir.mkdir(parents=True)
    results=[]
    for profile in profiles:
        if profile not in CONTACT_PROFILES:
            raise ValueError('Unexpected contact profile: %s' % profile)
        ep = base_dir / profile
        cmd = [sys.executable, str(PROJECT / 'main.py'), 'run',
               '--config', str(config), '--headless', '--contact-profile', profile,
               '--output', str(ep)]
        print('\n[AB] Starting contact profile',profile,flush=True)
        print('[AB CMD]', ' '.join(cmd),flush=True)
        lines=[]
        with (base_dir / (profile + '.log')).open('w', encoding='utf-8') as logfile:
            with subprocess.Popen(cmd,cwd=str(PROJECT),stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True,bufsize=1) as process:
                for line in process.stdout:
                    print(line,end='',flush=True)
                    logfile.write(line)
                    lines.append(line)
                code=process.wait()
        row=summary_from_episode(ep,profile,''.join(lines),code)
        results.append(row)
        print('[AB RESULT]',json.dumps(row,ensure_ascii=False),flush=True)
    (base_dir / 'comparison.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    keys=[]
    for row in results:
        for key in row:
            if key not in keys:keys.append(key)
    with (base_dir/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader();w.writerows(results)
    print('\n[AB DONE]',base_dir / 'comparison.json',flush=True)
    return results


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(PROJECT/'configs'/'skillwm_capture.json'))
    p.add_argument('--out-dir',required=True)
    p.add_argument('--profiles',nargs='+',choices=CONTACT_PROFILES,default=list(CONTACT_PROFILES))
    args=p.parse_args(argv)
    run(args.out_dir,args.config,profiles=args.profiles)


if __name__=='__main__':
    main()
