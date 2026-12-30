import json
from types import SimpleNamespace
import numpy as np
import pytest
from autoarm.physics_trace import PhysicsTraceRecorder
from autoarm.recovery_snapshot import save_snapshot, restore_snapshot,context_from_policy_rollout


def test_full_task_recovery_keeps_failed_regrasps_but_excludes_goal_states(tmp_path):
    import json
    from scripts.collect_fastwam_recovery import eligible_snapshot_rows
    actions=[dict(frame=16,task_success=False),dict(frame=32,task_success=True),
             dict(frame=48,task_success=False),dict(frame=64,task_success=False)]
    (tmp_path/'actions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in actions))
    snapshots=[dict(provenance=dict(policy_control_step=step,grasped=grasped))
               for step,grasped in [(0,False),(16,False),(32,False),(48,True),(64,False)]]
    (tmp_path/'recovery_snapshots.json').write_text(json.dumps(snapshots))
    assert [row['provenance']['policy_control_step'] for row in eligible_snapshot_rows(tmp_path)]==[16,64]
    assert [row['provenance']['policy_control_step'] for row in eligible_snapshot_rows(tmp_path,'release')]==[32]
    assert [row['provenance']['policy_control_step'] for row in eligible_snapshot_rows(tmp_path,'carry')]==[48]


def test_carry_recovery_uses_measured_preload_and_trial_lift_before_capture(monkeypatch):
    from autoarm.recovery_snapshot import prepare_expert_carry_recovery
    import autoarm.sim_env as sim
    monkeypatch.setattr(sim,'can_is_grasped',lambda env: True)
    monkeypatch.setattr(sim,'get_can_pos',lambda env: np.array([.17,-.27,.82]))
    calls=[]
    env=SimpleNamespace(data=SimpleNamespace(ctrl=np.array([.24])),_gripper_motor=0,
                        gripper_action_from_target=lambda angle:2*angle-1,
                        robots=[SimpleNamespace(controller=SimpleNamespace(
                            reset_goal=lambda: calls.append(('reset',None))))])
    ex=SimpleNamespace(env=env,recorder=None,
        _4c2_close_with_contact_guard=lambda xy: calls.append(('preload',xy.copy())) or True,
        _4c2_test_lift=lambda xy: calls.append(('trial',xy.copy())) or True,
        _capture_grasp_transform=lambda: calls.append(('capture',None)))
    assert prepare_expert_carry_recovery(ex)
    assert ex.gripper_cmd==pytest.approx(-.52)
    assert [x[0] for x in calls]==['reset','preload','trial','capture']
    assert np.array_equal(calls[1][1],[.17,-.27])
    calls.clear()
    ex._4c2_test_lift=lambda xy: False
    assert not prepare_expert_carry_recovery(ex)
    assert [x[0] for x in calls]==['reset','preload']


def test_carry_collection_builds_valid_command_sequence_and_preserves_instruction(tmp_path,monkeypatch):
    from scripts.collect_fastwam_recovery import recover
    from autoarm.config import validate
    import autoarm.runner
    root=tmp_path/'rollout';root.mkdir()
    instruction='Pick up the wtnmc_box carton and place it in the target bin.'
    (root/'rollout_summary.json').write_text(json.dumps(dict(instruction=instruction)))
    context=tmp_path/'context.json';context.write_text(json.dumps(dict(source_rollout=str(root))))
    snapshot=tmp_path/'snapshot.npz'
    np.savez(snapshot,metadata_json=np.array(json.dumps(dict(provenance=dict(
        grasped=True,object_xyz=[.17,-.27,.82])))))
    calls=[]
    def run(cfg,output,**kwargs):
        checked=validate(cfg)
        assert checked['task']['type']=='command_sequence'
        assert checked['task']['instruction']==instruction
        assert [row['name'] for row in checked['task']['commands']]==['LIFT','TRANSFER','LOWER','RELEASE']
        assert kwargs['initial_policy_context']['recovery_kind']=='carry'
        calls.append(kwargs)
        return dict(success=True)
    monkeypatch.setattr(autoarm.runner,'run',run)
    config=__import__('pathlib').Path(__file__).resolve().parents[1]/'configs/tcb710_realsense_fast.json'
    assert recover(config,snapshot,tmp_path/'result.hdf5',123,context,'carry')==0
    assert len(calls)==1


def fake_env():
    data=SimpleNamespace(**{name:np.arange(3,dtype=float) for name in PhysicsTraceRecorder.FIELDS},time=2.)
    calls=[]
    sim=SimpleNamespace(model=SimpleNamespace(nq=3,nv=3),data=data,forward=lambda:calls.append('forward'))
    return SimpleNamespace(sim=sim,robots=[SimpleNamespace(controller=SimpleNamespace(
        reset_goal=lambda:calls.append('goal')))]),calls


def test_snapshot_restores_complete_fields_then_resets_expert_goal(tmp_path):
    env,calls=fake_env()
    path=tmp_path/'snapshot.npz'
    original=env.sim.data.qpos.copy()
    report=save_snapshot(env,path,dict(policy_control_step=8,grasped=False))
    env.sim.data.qpos[:]=9.
    env.sim.data.time=10.
    restored=restore_snapshot(env,path)
    assert np.array_equal(env.sim.data.qpos,original)
    assert env.sim.data.time==2.
    assert restored['sha256']==report['sha256']
    assert calls==['forward','goal']
    with pytest.raises(FileExistsError):
        save_snapshot(env,path,{})


@pytest.mark.parametrize('corruption',['signature','shape','nonfinite'])
def test_invalid_snapshot_is_rejected_before_any_physics_mutation(tmp_path,corruption):
    env,calls=fake_env()
    path=tmp_path/'snapshot.npz'
    save_snapshot(env,path,{})
    with np.load(path) as archive:
        arrays={key:archive[key].copy() for key in archive.files}
    if corruption=='signature':
        metadata=json.loads(str(arrays['metadata_json']))
        metadata['model_signature']['nq']=99
        arrays['metadata_json']=np.array(json.dumps(metadata))
    elif corruption=='shape':
        arrays['ctrl']=np.zeros(4)
    else:
        arrays['qvel'][0]=np.nan
    np.savez(path,**arrays)
    env.sim.data.qpos[:]=9.
    with pytest.raises(ValueError):
        restore_snapshot(env,path)
    assert np.array_equal(env.sim.data.qpos,np.full(3,9.))
    assert calls==[]


def test_recovery_preserves_policy_reference_until_expert_records_its_own_reset(tmp_path):
    env,calls=fake_env()
    path=tmp_path/'snapshot.npz'
    save_snapshot(env,path,{})
    context=dict(controller_reference=dict(position=[.1,-.2,1.],quaternion=[0.,1.,0.,0.]),
                 measured_history8=[[0.]*8])
    restore_snapshot(env,path,policy_context=context)
    assert np.array_equal(env.robots[0].controller.reference_target_pos,[.1,-.2,1.])
    assert np.array_equal(env.robots[0].controller.reference_target_quat,[0.,1.,0.,0.])
    assert calls==['forward','goal']


def test_policy_context_uses_only_executed_past_observations(tmp_path):
    from autoarm.fastwam_action_contract import EEF_STATE_SPACE,target_quat
    (tmp_path/'rollout_summary.json').write_text(json.dumps(dict(state_space=EEF_STATE_SPACE,
        initial_measured_state8=[0.]*8)))
    rows=[dict(frame=i,model_state8=[float(i)]*8,state8=[float(i)/10]*8,
               action_sent=[.1,-.2,1.,0.,0.,.3,-.9],collision=False)
          for i in range(1,21)]
    (tmp_path/'actions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    context=context_from_policy_rollout(tmp_path,8)
    assert context['measured_history8']==[[float(i)]*8 for i in range(9)]
    assert context['measured_joint8']==[.8]*8
    assert np.allclose(context['controller_reference']['quaternion'],target_quat([0,0,.3]))
    assert context['controller_reference']['position']==[.1,-.2,1.]


def test_recovery_carries_original_observed_rgb_memory_with_encoder_provenance(tmp_path):
    from autoarm.fastwam_action_contract import EEF_STATE_SPACE
    summary=dict(state_space=EEF_STATE_SPACE,initial_measured_state8=[0.]*8,
                 initial_observed_rgb_feature3=[.1,.2,.3],head_checkpoint='/policy/head.pt')
    (tmp_path/'rollout_summary.json').write_text(json.dumps(summary))
    row=dict(frame=1,model_state8=[1.]*8,state8=[.1]*8,
             action_sent=[.1,-.2,1.,0.,0.,.3,-.9],collision=False)
    (tmp_path/'actions.jsonl').write_text(json.dumps(row)+'\n')
    context=context_from_policy_rollout(tmp_path,1)
    assert context['initial_observed_rgb_feature3']==[.1,.2,.3]
    assert context['policy_checkpoint']=='/policy/head.pt'
    summary['initial_observed_rgb_feature3']=[float('nan')]*3
    (tmp_path/'rollout_summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='RGB memory provenance'):
        context_from_policy_rollout(tmp_path,1)
