#!/usr/bin/env python3
"""Merge completed, audited batches without copying or changing raw HDF5 data."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random


def merge_batches(batches,out,*,seed=20261103,validation_ratio=.2,resplit=False):
    batches=[Path(p).expanduser().resolve() for p in batches]
    out=Path(out).expanduser().resolve()
    if out.exists():
        raise FileExistsError(out)
    if len(set(batches))!=len(batches) or not 0<validation_ratio<1:
        raise ValueError('Duplicate source batch or invalid validation ratio')
    rows=[]
    sources={}
    assignments={}
    for batch in batches:
        totals=json.loads((batch/'batch_totals.json').read_text())
        entries=json.loads((batch/'batch_summary.json').read_text())
        if (not totals.get('completed') or len(entries)!=totals.get('attempts_planned')
                or len(entries)!=totals.get('attempts_finished')):
            raise ValueError('Cannot merge incomplete batch: '+str(batch))
        split_names={label:{Path(line).name for line in (batch/f'{label}_episodes.txt').read_text().splitlines() if line}
                     for label in ('train','val')}
        approved_names={Path(r['episode']).name for r in entries if r.get('training_eligible')
                        and r.get('quality_pass') and r.get('class')=='success'}
        if (split_names['train']&split_names['val'] or
                split_names['train']|split_names['val']!=approved_names):
            raise ValueError('Source split leaks or omits approved episodes: '+str(batch))
        for label,names in split_names.items():
            for name in names:
                assignments[name]=label
        for original in entries:
            row=dict(original)
            old=Path(row['episode'])
            source=(batch/old.name) if (batch/old.name).is_file() else old
            source=source.resolve()
            if old.name in sources:
                raise ValueError('Duplicate episode filename: '+old.name)
            eligible=bool(row.get('training_eligible') and row.get('quality_pass')
                          and row.get('class')=='success')
            if eligible and not source.is_file():
                raise FileNotFoundError(source)
            sources[old.name]=source
            row.update(episode=str(out/old.name),source_episode=str(source),source_batch=str(batch))
            rows.append(row)
    approved=[r for r in rows if r.get('training_eligible') and r.get('quality_pass')
              and r.get('class')=='success']
    if len(approved)<2:
        raise ValueError('Need two or more successful quality-approved episodes')
    if resplit:
        random.Random(seed).shuffle(approved)
        nval=max(1,min(len(approved)-1,round(len(approved)*validation_ratio)))
        validation=sorted(r['episode'] for r in approved[:nval])
        train=sorted(r['episode'] for r in approved[nval:])
    else:
        validation=sorted(r['episode'] for r in approved if assignments[Path(r['episode']).name]=='val')
        train=sorted(r['episode'] for r in approved if assignments[Path(r['episode']).name]=='train')
    if not validation or not train:
        raise ValueError('Merged train and validation splits must both be nonempty')
    out.mkdir(parents=True,exist_ok=False)
    # Hard links preserve the bytes and consume no second HDF5 payload copy.
    # If source directories are later archived, the merged dataset remains valid.
    for name,source in sources.items():
        if source.is_file():
            os.link(source,out/name)
    def write(name,value):
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    write('batch_summary.json',rows)
    totals=dict(completed=True,attempts_planned=len(rows),attempts_finished=len(rows),
        counts=dict(Counter(r['class'] for r in rows)),quality_pass=sum(bool(r.get('quality_pass')) for r in rows),
        training_eligible=len(approved),training_episodes=len(train),validation_episodes=len(validation),
        split_unit='independent Episode',source_batches=[str(p) for p in batches],
        split_seed=seed if resplit else None,validation_ratio=len(validation)/len(approved),
        source_splits_preserved=not resplit,storage='hard links; original HDF5 bytes unchanged',
        important='Only quality-approved successful episodes are included in train/validation manifests.')
    write('batch_totals.json',totals)
    (out/'train_episodes.txt').write_text(''.join(p+'\n' for p in train))
    (out/'val_episodes.txt').write_text(''.join(p+'\n' for p in validation))
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261103)
    p.add_argument('--validation-ratio',type=float,default=.2)
    p.add_argument('--resplit',action='store_true',
                   help='Create a fresh split; default preserves source splits for warm starts')
    args=p.parse_args()
    print(json.dumps(merge_batches(args.batch,args.out,seed=args.seed,
                                  validation_ratio=args.validation_ratio,resplit=args.resplit),indent=2))


if __name__=='__main__':
    main()
