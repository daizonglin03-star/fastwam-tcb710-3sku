#!/usr/bin/env python3
"""Merge audited training exports with official LeRobot aggregation, copying videos.

Existing source rows, causal reference/history sidecars and compressed videos
are checked exactly. Validation episodes remain excluded from the new export.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def file_hash(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def rows(root,column):
    parts=[pq.read_table(p,columns=['index',column]).to_pandas()
           for p in sorted((root/'data').rglob('*.parquet'))]
    import pandas as pd
    table=pd.concat(parts).sort_values('index')
    if not np.array_equal(table['index'],np.arange(len(table))):
        raise ValueError('Dataset has missing or duplicated frame indices')
    return np.stack(table[column].to_numpy())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exports',type=Path,nargs='+',required=True)
    parser.add_argument('--validation-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists() or len(args.exports)<2:
        raise ValueError('Need at least two exports and a new output directory')
    reports=[json.loads((root/'fastwam_export_report.json').read_text()) for root in args.exports]
    audits=[json.loads((root/'training_source_audit.json').read_text()) for root in args.exports]
    keys=['state_space','action_space','source_video_fps','image_shape',
          'video_sample_stride_for_fastwam','action_horizon_for_fastwam']
    if any(any(r[k]!=reports[0][k] for k in keys) for r in reports):
        raise ValueError('Cannot merge different action/state/image contracts')
    if any(not a['passed'] or not a['training_only'] or a['validation_overlap'] for a in audits):
        raise ValueError('Only audited training-only exports can be aggregated')
    episodes=[entry for report in reports for entry in report['episodes']]
    names=[Path(entry['source']).name for entry in episodes]
    validation=json.loads((args.validation_dir/'fastwam_export_report.json').read_text())
    heldout={Path(entry['source']).name for entry in validation['episodes']}
    if len(set(names))!=len(names) or heldout.intersection(names):
        raise ValueError('Duplicate or validation episode in training sources')
    source_batches=[batch for audit in audits for batch in audit['source_batches']]
    if len(set(source_batches))!=len(source_batches):
        raise ValueError('Source recovery batches overlap across exports')
    archives=[np.load(root/'controller_observations.npz',allow_pickle=False) for root in args.exports]
    try:
        if any(set(a.files)!=set(archives[0].files) for a in archives):
            raise ValueError('Causal sidecar fields differ')
        sidecars={key:np.concatenate([a[key] for a in archives]) for key in archives[0].files}
    finally:
        for archive in archives:
            archive.close()
    expected_frames=sum(report['frames_exported'] for report in reports)
    if (len(sidecars['reference7'])!=expected_frames or len(sidecars['transition'])!=expected_frames
            or len(sidecars['history_before8'])!=len(episodes)):
        raise ValueError('Causal sidecars have different frame or episode counts')
    from lerobot.datasets.aggregate import aggregate_datasets
    repo_id='local/tcb710_aggregated_training_recoveries'
    aggregate_datasets(repo_ids=[r['repo_id'] for r in reports],roots=args.exports,
                       aggr_repo_id=repo_id,aggr_root=args.out,
                       concatenate_videos=False,concatenate_data=False)
    row_checks={}
    for column in ('action','observation.state'):
        expected=np.concatenate([rows(root,column) for root in args.exports])
        actual=rows(args.out,column)
        row_checks[column]=np.array_equal(expected,actual)
        if not row_checks[column]:
            raise RuntimeError('Official aggregation changed action/state rows: '+column)
    expected_episodes=np.repeat(np.arange(len(episodes)),[entry['actions'] for entry in episodes])
    if not np.array_equal(rows(args.out,'episode_index'),expected_episodes):
        raise RuntimeError('Aggregated episode boundaries differ from HDF5 provenance')
    source_videos=Counter(file_hash(path) for root in args.exports for path in (root/'videos').rglob('*.mp4'))
    copied_videos=Counter(file_hash(path) for path in (args.out/'videos').rglob('*.mp4'))
    if source_videos!=copied_videos:
        raise RuntimeError('Copied compressed videos differ from source exports')
    sidecar_path=args.out/'controller_observations.npz'
    np.savez_compressed(sidecar_path,**sidecars)
    report=dict(reports[0],repo_id=repo_id,dataset_dir=str(args.out.resolve()),
                episodes_exported=len(episodes),frames_exported=expected_frames,episodes=episodes,
                controller_observations=dict(reports[0]['controller_observations'],sha256=file_hash(sidecar_path)))
    (args.out/'fastwam_export_report.json').write_text(json.dumps(report,indent=2)+'\n')
    proof=dict(passed=True,training_only=True,source_batches=source_batches,
               source_attempts=sum(a['source_attempts'] for a in audits),episodes=len(episodes),
               frames=expected_frames,validation_overlap=0,validation_episodes=len(heldout),
               aggregation='official_lerobot_copy_without_video_reencoding',
               source_exports=[str(root.resolve()) for root in args.exports],
               action_and_state_rows_exact=row_checks,compressed_video_files_exact=sum(source_videos.values()),
               causal_sidecars_exact=True)
    (args.out/'training_source_audit.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2),flush=True)


if __name__=='__main__':
    main()
