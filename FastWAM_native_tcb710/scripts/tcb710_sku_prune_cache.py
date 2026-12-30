#!/usr/bin/env python3
"""Release completed development RGB caches after verifying videos and hashes."""
import argparse
from pathlib import Path

from tcb710_native_data import read,write
from tcb710_sku_online import prune_verified_frame_cache


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();root=a.runs.resolve();rows=[]
    for path in sorted(root.rglob('rollout_summary.json')):
        trial=read(path)
        if trial.get('frame_cache_pruned') or trial.get('status')=='running' or not trial.get('video'):
            continue
        assert Path(trial['output']).resolve()==path.parent
        frames=list((path.parent/'frames').glob('frame_*.png'))
        if not frames:continue
        size=sum(f.stat().st_size for f in frames)
        prune_verified_frame_cache(trial)
        rows.append(dict(output=str(path.parent),png_files=len(frames),bytes_released=size,
                         frame_cache_manifest_sha256=trial['frame_cache_manifest_sha256']))
        print('[PRUNED CACHE]',path.parent.name,len(frames),round(size/2**20,1),'MiB',flush=True)
    write(a.out,dict(passed=True,scope=str(root),completed_rollouts=len(rows),
        bytes_released=sum(r['bytes_released'] for r in rows),
        retained=['action_logs','scene_requests','verified_videos','frame_hash_manifests','physics_snapshots','raw_expert_HDF5'],
        records=rows))


if __name__=='__main__':main()
