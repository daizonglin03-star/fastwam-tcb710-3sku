import json
from pathlib import Path
import pytest
from scripts.merge_fastwam_batches import merge_batches


def batch(root,names,*,failed=None,complete=True):
    root.mkdir()
    rows=[]
    for name in names:
        path=root/name
        path.write_bytes(b'original HDF5 payload')
        good=name!=failed
        rows.append(dict(episode=str(path),training_eligible=good,quality_pass=good,
                         **{'class':'success' if good else 'observed_failure'}))
    (root/'batch_summary.json').write_text(json.dumps(rows))
    (root/'batch_totals.json').write_text(json.dumps(dict(completed=complete,
        attempts_planned=len(rows),attempts_finished=len(rows))))
    good=[r['episode'] for r in rows if r['training_eligible']]
    val=good[-1:] if len(good)>1 else []
    train=good[:-1] if val else good
    (root/'train_episodes.txt').write_text(''.join(p+'\n' for p in train))
    (root/'val_episodes.txt').write_text(''.join(p+'\n' for p in val))
    return root


def test_merge_preserves_payloads_and_excludes_failed_episodes_from_both_splits(tmp_path):
    first=batch(tmp_path/'first',['ep1.hdf5','ep2.hdf5','ep3.hdf5'])
    second=batch(tmp_path/'second',['ep4.hdf5','ep5.hdf5'],failed='ep5.hdf5')
    out=tmp_path/'merged'
    totals=merge_batches([first,second],out,validation_ratio=.25)
    train=set((out/'train_episodes.txt').read_text().splitlines())
    val=set((out/'val_episodes.txt').read_text().splitlines())
    assert not train&val
    assert len(train)==3 and len(val)==1
    assert {Path(p).name for p in val}=={'ep3.hdf5'}
    assert totals['source_splits_preserved']
    assert str(out/'ep5.hdf5') not in train|val
    assert totals['training_eligible']==4 and totals['attempts_finished']==5
    assert (out/'ep1.hdf5').stat().st_ino==(first/'ep1.hdf5').stat().st_ino
    (first/'ep1.hdf5').unlink()
    assert (out/'ep1.hdf5').read_bytes()==b'original HDF5 payload'


def test_duplicate_episode_names_are_rejected_before_creating_output(tmp_path):
    first=batch(tmp_path/'first',['ep1.hdf5','ep2.hdf5'])
    second=batch(tmp_path/'second',['ep1.hdf5','ep3.hdf5'])
    with pytest.raises(ValueError,match='Duplicate episode'):
        merge_batches([first,second],tmp_path/'merged')
    assert not (tmp_path/'merged').exists()


def test_incomplete_source_batch_is_rejected(tmp_path):
    first=batch(tmp_path/'first',['ep1.hdf5','ep2.hdf5'],complete=False)
    with pytest.raises(ValueError,match='incomplete batch'):
        merge_batches([first],tmp_path/'merged')
