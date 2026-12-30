#!/usr/bin/env python3
"""Derive explicit appearance descriptions, preserving recorded task provenance."""
import argparse
from pathlib import Path
import shutil

from tcb710_native_data import ROOT, cache_path, digest, read, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--instructions',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--appearance-audit',type=Path,
                   help='Require exact instructions and source-artwork hashes from a reviewed asset-appearance audit')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    manifest=read(a.prepared/'data_manifest.json')
    mapping=read(a.instructions)
    assert set(mapping)=={row['target_sku'] for row in manifest['train']+manifest['val']}
    appearance=None
    if a.appearance_audit:
        appearance=read(a.appearance_audit)
        assert appearance['passed'] and appearance['instruction_by_sku']==mapping
        for sources in appearance['sources'].values():
            for path,expected in sources.items():
                assert digest(path)==expected, path
    for sku, instruction in mapping.items():
        assert sku in instruction and 'place it in the target bin' in instruction
        target=cache_path(instruction)
        source=a.cache/target.name
        assert source.is_file()
        if target.exists():
            assert digest(target)==digest(source)
        else:
            shutil.copy2(source,target)
    for row in manifest['train']+manifest['val']:
        row['recorded_instruction']=row.get('recorded_instruction',row['instruction'])
        row['instruction']=mapping[row['target_sku']]
    manifest.update(instruction_by_sku=mapping,
        conditioning_text_provenance=dict(source_prepared=str(a.prepared.resolve()),
          source_manifest_sha256=digest(a.prepared/'data_manifest.json'),
          change='SKU identity preserved; update explicit task descriptions; raw HDF5 unchanged',
          appearance_audit=str(a.appearance_audit.resolve()) if a.appearance_audit else None,
          appearance_audit_sha256=digest(a.appearance_audit) if a.appearance_audit else None,
          original_recorded_instruction_retained_per_episode=True))
    a.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(a.prepared/'dataset_stats.json',a.out/'dataset_stats.json')
    assert digest(a.out/'dataset_stats.json')==manifest['stats_sha256']
    write(a.out/'data_manifest.json',manifest)
    write(a.out/'conditioning_text_audit.json',dict(passed=True,instruction_by_sku=mapping,
          raw_files_modified=False,normalization_changed=False,target_identity_changed=False,
          asset_appearance_verified=appearance is not None,
          text_cache_sha256={sku:digest(cache_path(text)) for sku,text in mapping.items()}))
    print('Prepared explicit appearance descriptions:',a.out,flush=True)


if __name__=='__main__':
    main()
