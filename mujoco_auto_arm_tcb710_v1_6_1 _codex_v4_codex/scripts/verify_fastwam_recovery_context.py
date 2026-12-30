#!/usr/bin/env python3
"""Audit real recovery physics, controller observations and preceding history."""
import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from autoarm.fastwam_action_contract import encode_target,read_policy_states,read_reference_observations


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,nargs='+',required=True)
    p.add_argument('--export',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    totals=[]
    records={}
    for batch in args.batch:
        total=json.loads((batch/'batch_totals.json').read_text())
        if not total['completed']:
            raise ValueError('Recovery collection is incomplete')
        totals.append(total)
        for row in json.loads((batch/'batch_summary.json').read_text()):
            name=Path(row['episode']).name
            if name in records:
                raise ValueError('Duplicate recovery episode: '+name)
            records[name]=row
    report=json.loads((args.export/'fastwam_export_report.json').read_text())
    rows=[]
    cursor=0
    with np.load(args.export/'controller_observations.npz') as sidecar:
        for ep,entry in enumerate(report['episodes']):
            source=Path(entry['source'])
            record=records[source.name]
            if not record['training_eligible']:
                raise ValueError('Ineligible recovery exported')
            with h5py.File(source) as h, np.load(record['offline_recovery']['path']) as snapshot:
                context=json.loads(h.attrs['initial_policy_context_json'])
                differences={name:float(np.abs(h['state/simulation'][name][0]-snapshot[name]).max())
                             for name in ('qpos','qvel','ctrl')}
                ref=context['controller_reference']
                expected_ref=encode_target(ref['position'],ref['quaternion'],0.)
                actual_ref=read_reference_observations(h)[0]
                differences['controller_reference']=float(np.abs(expected_ref[:6]-actual_ref[:6]).max())
                history=np.asarray(context['measured_history8'],dtype=np.float32)
                prior=history[-128:-1]
                expected_history=np.concatenate([np.repeat(history[:1],127-len(prior),axis=0),prior])
                differences['preceding_history']=float(np.abs(sidecar['history_before8'][ep]-expected_history).max())
                measured=read_policy_states(h,report['state_space'])[0]
                refresh=measured-history[-1]
                passed=(all(differences[k]==0. for k in ('qpos','qvel','ctrl','preceding_history'))
                        and differences['controller_reference']<1e-6)
                rows.append(dict(episode=source.name,passed=passed,errors=differences,
                                 source_history_length=len(history),
                                 observation_refresh_xyz_m=float(np.linalg.norm(refresh[:3])),
                                 observation_refresh_rotvec_rad=float(np.linalg.norm(refresh[3:6]))))
                cursor+=int(entry['actions'])
        if cursor!=len(sidecar['reference7']) or len(rows)!=len(sidecar['history_before8']):
            raise ValueError('Export observation/history row count differs')
    result=dict(kind='offline_expert_recovery_input_context_audit',
                passed=bool(rows) and all(r['passed'] for r in rows),
                episodes=len(rows),frames=cursor,source_attempts=sum(t['attempts_finished'] for t in totals),
                rows=rows)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
