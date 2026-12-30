from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from scripts import collect_fastwam_batch as collection


def write_episode(path, *, interrupted=False, grasped=False, speed=.0):
    with h5py.File(path, 'w') as h:
        inside=np.ones(30,dtype=bool)
        if interrupted:
            inside[-6]=False
        h['contact/in_target']=inside
        h['contact/grasped']=np.full(30,grasped,dtype=bool)
        velocity=np.zeros((30,6));velocity[:,0]=speed
        h['object/can_velocity']=velocity


@pytest.mark.parametrize('options,tail', [({},30),({'interrupted':True},5),
                                         ({'grasped':True},0),({'speed':.02},0)])
def test_training_requires_consecutive_released_stationary_tail(tmp_path,options,tail):
    path=tmp_path/'episode.hdf5';write_episode(path,**options)
    result=collection.audit_placement_tail(path)
    assert result['tail_stable_steps']==tail
    assert result['passed']==(tail>=20)


def test_successful_episode_with_short_tail_is_excluded_from_training(tmp_path,monkeypatch):
    path=tmp_path/'episode.hdf5';write_episode(path,interrupted=True)
    monkeypatch.setattr(collection,'collect_one',lambda row,timeout:dict(row,**{'class':'success'}))
    monkeypatch.setattr(collection,'audit_one',lambda *a,**kw:dict(episode_result='success'))
    args=SimpleNamespace(timeout_seconds=10,min_actions=64,allow_static=False,
                         full_validation=True,min_placement_stable_steps=20)
    row=dict(episode=str(path),source_xy_requested=[.17,-.27])
    result=collection.collect_and_validate(row,args)
    assert not result['quality_pass'] and not result['training_eligible']
    assert result['terminal_placement']['tail_stable_steps']==5
    assert 'requires 20' in result['validation_error']
