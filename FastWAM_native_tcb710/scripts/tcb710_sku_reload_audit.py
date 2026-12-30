#!/usr/bin/env python3
"""Compare all three task predictions before/after full upstream export."""
import argparse
from pathlib import Path
import numpy as np

from tcb710_native_data import (Samples, digest, episodes_from_manifest, normalizers,
                                prepared_stats, read, text_context, write)
from tcb710_native_model import checkpoint_metadata, load_model
from tcb710_native_online import infer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    a=p.parse_args()
    metadata=checkpoint_metadata(a.checkpoint)
    prepared=Path(metadata['prepared'])
    stats=prepared_stats(prepared)
    val=episodes_from_manifest(read(prepared/'data_manifest.json'))[1]
    samples=Samples(val,stats)
    state_norm,action_norm=normalizers(stats)
    model=load_model(a.checkpoint)
    rows=[]
    for sku in ('wtnmc_box','wznnhz_box','ylcnn_box'):
        ep=next(i for i,r in enumerate(val) if r['target_sku']==sku)
        row=val[ep]
        for fraction in (0.,.25,.75):
            frame=int(fraction*len(row['actions']))
            sample=samples.get(ep,frame)
            prediction=infer(model,sample['image'][0],row['states'][frame],state_norm,action_norm,
                             text_context(row['instruction']),2026110490,20,True)
            rows.append(dict(target_sku=sku,instruction=row['instruction'],source=row['source'],
                             frame=frame,prediction=prediction.tolist()))
    proof=dict(kind='three_instruction_full_checkpoint_reload_equivalence',checkpoint=str(a.checkpoint.resolve()),
               checkpoint_sha256=digest(a.checkpoint),stats_sha256=metadata['stats_sha256'],
               strict_original_model_load=True,cases=rows)
    if a.reference:
        previous=read(a.reference)
        assert len(previous['cases'])==len(rows)
        maximum=0.
        for old,new in zip(previous['cases'],rows):
            for key in ('target_sku','instruction','source','frame'):
                assert old[key]==new[key]
            x,y=np.array(old['prediction']),np.array(new['prediction'])
            maximum=max(maximum,float(np.max(np.abs(x-y))))
            np.testing.assert_allclose(x,y,rtol=0,atol=1e-6)
        proof.update(passed=True,maximum_absolute_prediction_difference=maximum,
                     reference_sha256=digest(a.reference),absolute_tolerance=1e-6)
    write(a.out,proof)
    print({k:v for k,v in proof.items() if k!='cases'},flush=True)


if __name__=='__main__':
    main()
