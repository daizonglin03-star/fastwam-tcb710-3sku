#!/usr/bin/env python3
"""Compare successful Episode-level Skill durations and control-step counts.

Read-only comparison. No assumptions about contact or grasp success beyond
recorded summary status; physical safety must be reviewed in the simulation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SKILLS = ('APPROACH','GRASP','LIFT','TRANSFER','LOWER','RELEASE')


def read_episode(path):
    path=Path(path)
    if path.is_dir(): path = path/'episode_summary.json'
    d=json.loads(path.read_text(encoding='utf-8'))
    s=d.get('config',{}).get('simulation',{})
    phases={x['name']:int(x['steps']) for x in d.get('skill_results',[])}
    return dict(path=str(path),status=d.get('status'),success=bool(d.get('success')),
                task_success=bool(d.get('task_success')),
                profile=d.get('grasp_speed_profile','proven'),
                contact_profile=s.get('contact_profile','baseline'),
                seed=s.get('seed'),
                control_hz=s.get('control_hz',20),
                steps=phases)


def comparison(baseline,candidate):
    for item in ('seed','contact_profile','control_hz'):
        if baseline[item]!=candidate[item]:
            raise ValueError('Cannot compare different %s: %r vs %r' % (
                item, baseline[item],candidate[item]))
    if baseline['control_hz']!=20:
        raise ValueError('Expected 20 Hz')
    rows=[]
    for skill in SKILLS:
        old=baseline['steps'].get(skill)
        new=candidate['steps'].get(skill)
        if old is not None and new is not None:
            rows.append(dict(skill=skill,baseline_steps=old,candidate_steps=new,
                             saved_steps=old-new, baseline_s=old/20,
                             candidate_s=new/20,saved_s=(old-new)/20,
                             percent_saved=round(100*(old-new)/old,2) if old else None))
    return dict(baseline=baseline,candidate=candidate,rows=rows,
                comparable_success=bool(baseline['task_success'] and candidate['task_success']))


def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('baseline',help='v1.6.7 successful Episode')
    ap.add_argument('candidate',help='v1.6.8 opt-in adaptive Episode')
    ap.add_argument('--strict',action='store_true',help='Exit nonzero if candidate task is not successful')
    ap.add_argument('--json-out',help='Write comparison JSON')
    args=ap.parse_args(argv)
    try:
        report=comparison(read_episode(args.baseline),read_episode(args.candidate))
    except (ValueError,OSError,KeyError,json.JSONDecodeError) as e:
        ap.error(str(e))
    print('Baseline:',report['baseline']['status'],report['baseline']['profile'])
    print('Candidate:',report['candidate']['status'],report['candidate']['profile'])
    print(f"{'SKILL':12} {'old_steps':>10} {'fast_steps':>10} {'saved_s':>10} {'saved_%':>9}")
    for row in report['rows']:
        print('%-12s %10d %10d %10.2f %9.2f' %
              (row['skill'],row['baseline_steps'],row['candidate_steps'],
               row['saved_s'],row['percent_saved']))
    print('Both full tasks successful:',report['comparable_success'])
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return 0 if (not args.strict or report['comparable_success']) else 1


if __name__=='__main__':
    raise SystemExit(main())
