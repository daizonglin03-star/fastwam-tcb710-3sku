#!/usr/bin/env python3
"""Export trained original layers as a full upstream-loadable FastWAM checkpoint."""
import argparse
from pathlib import Path
import shutil
import torch
from tcb710_native_data import ROOT, BASE, write, digest


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    assert not args.out.exists()
    payload=torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    assert payload['format']=='fastwam_tcb710_native_v1'
    original=torch.load(BASE,map_location='cpu',weights_only=True,mmap=True)
    output=dict(mot=dict(original['mot']),proprio_encoder=dict(original['proprio_encoder']),
                step=payload['step'],torch_dtype=original['torch_dtype'])
    changed=[]
    for name,value in payload['trained_parameters'].items():
        if name.startswith('action_expert.'):
            group,key='mot','mixtures.action.'+name.removeprefix('action_expert.')
        elif name.startswith('video_expert.'):
            group,key='mot','mixtures.video.'+name.removeprefix('video_expert.')
        elif name.startswith('proprio_encoder.'):
            group,key='proprio_encoder',name.removeprefix('proprio_encoder.')
        else:
            raise ValueError('Non-native trained parameter: '+name)
        assert key in output[group] and output[group][key].shape==value.shape
        if not torch.equal(output[group][key],value):changed.append(name)
        output[group][key]=value
    for group in ['mot','proprio_encoder']:
        assert output[group].keys()==original[group].keys()
        assert all(output[group][key].shape==original[group][key].shape for key in original[group])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(output,args.out)
    prepared = Path(payload['prepared'])
    bundled = args.out.parent / (args.out.stem + '_normalization')
    bundled.mkdir(exist_ok=False)
    for name in ['dataset_stats.json', 'data_manifest.json']:
        shutil.copy2(prepared / name, bundled / name)
    assert digest(bundled / 'dataset_stats.json') == payload['stats_sha256']
    write(args.out.with_suffix('.json'),dict(format='upstream_full_fastwam_checkpoint',
          checkpoint=str(args.out.resolve()),checkpoint_sha256=digest(args.out),
          source_checkpoint=str(args.checkpoint.resolve()),source_sha256=digest(args.checkpoint),
          base_checkpoint=str(BASE),added_model_keys=0,changed_original_tensors=changed,
          prepared=str(bundled.resolve()),source_prepared=payload['prepared'],stats_sha256=payload['stats_sha256'],
          policy_inputs=payload['training_config']['policy_inputs'],
          model_source_sha256=payload['model_source_sha256']))
    print('Exported upstream-compatible checkpoint:',args.out)


if __name__=='__main__':main()
