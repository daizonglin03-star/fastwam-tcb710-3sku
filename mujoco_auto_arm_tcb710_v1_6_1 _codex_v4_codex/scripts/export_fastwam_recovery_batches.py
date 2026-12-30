#!/usr/bin/env python3
"""Export approved training-only recoveries while preserving the held-out split."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,nargs='+',required=True)
    parser.add_argument('--validation-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    validation=json.loads((args.validation_dir/'fastwam_export_report.json').read_text())
    heldout={Path(row['source']).name for row in validation['episodes']}
    sources=[]
    attempts=0
    for batch in args.batch:
        totals=json.loads((batch/'batch_totals.json').read_text())
        rows=json.loads((batch/'batch_summary.json').read_text())
        if (not totals['completed'] or len(rows)!=totals['attempts_planned']
                or len(rows)!=totals['attempts_finished']):
            raise ValueError('Recovery batch is incomplete: '+str(batch))
        if (batch/'val_episodes.txt').read_text().strip():
            raise ValueError('Recovery batches must be training only')
        approved={Path(row['episode']).name for row in rows if row['training_eligible']
                  and row['quality_pass'] and row['class']=='success'}
        manifest=[Path(line) for line in (batch/'train_episodes.txt').read_text().splitlines() if line]
        if len(manifest)!=len(approved) or {path.name for path in manifest}!=approved:
            raise ValueError('Recovery manifest differs from quality-approved successes')
        sources.extend(path.resolve() for path in manifest)
        attempts+=len(rows)
    names=[path.name for path in sources]
    if len(set(names))!=len(names) or heldout.intersection(names):
        raise ValueError('Recovery episodes duplicate a source or overlap validation')
    from autoarm.fastwam_adapter import export_lerobot_v3
    from autoarm.fastwam_action_contract import TARGET_ACTION_SPACE,EEF_STATE_SPACE
    report=export_lerobot_v3(sources,args.out,repo_id='local/tcb710_training_recoveries',
                            reject_static=True,action_space=TARGET_ACTION_SPACE,state_space=EEF_STATE_SPACE)
    if report['episodes_exported']!=len(sources) or report['episodes_skipped']:
        raise RuntimeError('Approved recoveries did not all export')
    proof=dict(passed=True,training_only=True,source_batches=[str(p.resolve()) for p in args.batch],
               source_attempts=attempts,episodes=len(sources),frames=report['frames_exported'],
               validation_overlap=0,validation_episodes=len(heldout))
    (args.out/'training_source_audit.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2),flush=True)


if __name__=='__main__':
    main()
