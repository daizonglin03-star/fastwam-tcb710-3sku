"""Control/data contract regressions independent of GPU and recorded episodes."""
import h5py
import json
import numpy as np
import pytest

from autoarm.fastwam_action_contract import (
    DOWNWARD_QUAT, TARGET_ACTION_SPACE, encode_target, read_target_actions,
    rotvec_to_quat, target_quat,read_reference_observations,
    read_policy_states, EEF_STATE_SPACE, JOINT_STATE_SPACE,
    EEF_OFFSET_ACTION_SPACE,target_to_eef_offset,eef_offset_to_target,read_eef_offset_actions,
)
from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter, SafetyStop
from test_fastwam_online_bridge_contract import FakeEnv
from test_fastwam_adapter import make_v3, FakeWriter
from autoarm.fastwam_adapter import export_lerobot_v3


@pytest.mark.parametrize('state_space,refresh',[(JOINT_STATE_SPACE,False),(EEF_STATE_SPACE,False),
                                              (EEF_STATE_SPACE,True)])
def test_initial_reference_gripper_and_preceding_recovery_history_are_causal(tmp_path,state_space,refresh):
    path=make_v3(tmp_path/'episode.hdf5')
    with h5py.File(path,'r+') as h:
        h.attrs['controller_reset_events_recorded']=True
        state=h.require_group('state')
        state.attrs.update(initial_reference_target_pos=[0.,0.,1.],
                           initial_reference_target_quat=DOWNWARD_QUAT,
                           initial_gripper_command=-.6)
        state.create_dataset('controller_reset_before_action',data=np.zeros(34,dtype=int))
        state.create_dataset('controller_reset_during_action',data=np.zeros(34,dtype=int))
        h.create_dataset('joint_velocity',data=np.zeros_like(h['joint']))
        first=read_policy_states(h,state_space)[0].tolist()
        if refresh:
            first[0]+=.001
        context=dict(state_space=state_space,measured_history8=[[-.2]*8,first],
                     measured_joint8=np.asarray(h['joint'][0]).tolist())
        h.attrs['initial_policy_context_json']=json.dumps(context)
        assert read_reference_observations(h)[0,6]==pytest.approx(-.6)
    export_lerobot_v3([path],tmp_path/'export',image_size=32,writer_cls=FakeWriter,
                      action_space=TARGET_ACTION_SPACE,state_space=state_space)
    with np.load(tmp_path/'export/controller_observations.npz') as sidecar:
        assert sidecar['history_before8'].shape==(1,127,8)
        assert np.allclose(sidecar['history_before8'][0],-.2)
        assert sidecar['reference7'][0,6]==pytest.approx(-.6)
    if refresh:
        from autoarm.fastwam_adapter import export_reference_observations
        report=json.loads((tmp_path/'export/fastwam_export_report.json').read_text())
        assert report['episodes'][0]['initial_observation_refresh_delta8'][0]==pytest.approx(-.001)
        with h5py.File(path,'r+') as h:
            context['measured_joint8'][0]+=.1
            h.attrs['initial_policy_context_json']=json.dumps(context)
        with pytest.raises(ValueError,match='joint/state mismatch'):
            export_reference_observations(tmp_path/'export')


def test_measured_cartesian_state_uses_current_pose_and_gripper_velocity(tmp_path):
    path=make_v3(tmp_path/'episode.hdf5')
    with h5py.File(path,'r+') as h:
        h['eef_pose'][:,:3]=[.12,-.25,1.1]
        h['eef_pose'][:,3:]=target_quat([.1,-.2,.3])
        velocity=np.zeros_like(h['joint'])
        velocity[:,7]=.25
        h.create_dataset('joint_velocity',data=velocity)
        state=read_policy_states(h,EEF_STATE_SPACE)
        assert state.shape==h['joint'].shape
        assert np.allclose(state[:,:6],[.12,-.25,1.1,.1,-.2,.3])
        assert np.array_equal(state[:,6],h['joint'][:,7])
        assert np.allclose(state[:,7],.25)
        assert np.array_equal(read_policy_states(h,JOINT_STATE_SPACE),h['joint'])
        h['eef_pose'][1,0]=.3
        assert read_policy_states(h,EEF_STATE_SPACE)[0,0]==pytest.approx(.12)
        with pytest.raises(ValueError,match='Unknown robot state'):
            read_policy_states(h,'unknown')
    report=export_lerobot_v3([path],tmp_path/'pose_export',image_size=32,
                             writer_cls=FakeWriter,state_space=EEF_STATE_SPACE)
    assert report['state_space']==EEF_STATE_SPACE
    assert np.allclose(FakeWriter.instance.episodes[0][0]['observation.state'],state[0])
    assert FakeWriter.instance.kwargs['features']['observation.state']['names'][0]=='eef_x_m'


@pytest.mark.parametrize("vector", ([0,0,0], [0,np.pi,0], [.2,-.3,.1], [np.pi,0,0]))
def test_rotation_round_trip_including_half_turn(vector):
    q = target_quat(vector)
    encoded = encode_target([.1,.2,1.1], -q, -.4)
    assert abs(np.dot(q, target_quat(encoded[3:6]))) == pytest.approx(1.)


def test_measured_offset_round_trip_uses_live_pose_and_world_rotation():
    pose=np.r_[[.12,-.2,.9],target_quat([.3,-.2,.1])]
    target=np.array([.17,-.27,.82,-.2,.1,-.4,-.5])
    offset=target_to_eef_offset(target,pose)
    assert np.allclose(offset[:3],[.05,-.07,-.08])
    assert np.allclose(eef_offset_to_target(offset,pose),target)
    moved=pose.copy()
    moved[:3]+=.01
    assert np.allclose(eef_offset_to_target(offset,moved)[:3],target[:3]+.01)


def test_target_overrides_stale_position_and_orientation_without_hold():
    env = FakeEnv(object_xyz=(0,0,1.))
    ctl = env.robots[0].controller
    ctl.reference_target_pos[:] = [10,20,30]
    ctl.reference_target_quat = rotvec_to_quat([1,0,0])
    adapter = FastWAMTargetAdapter(env)
    command = np.array([.08,0,1.1,.2,.1,-.2,-1.])
    _, diag = adapter.step(command)
    assert np.array_equal(ctl.reference_target_pos, command[:3])
    assert np.allclose(ctl.reference_target_quat, target_quat(command[3:6]))
    assert np.array_equal(env.actions[-1][:6], np.zeros(6))
    assert diag['tracking_hold_steps'] == 0
    assert diag['action_space'] == TARGET_ACTION_SPACE
    assert not diag['expert_reset_events_used']
    assert ctl.reset_count == 0
    # Repeated absolute targets must not accumulate delta or reference drift.
    adapter.step(command)
    assert np.array_equal(ctl.reference_target_pos, command[:3])


def test_rejected_target_does_not_mutate_reference_or_step():
    env = FakeEnv()
    ctl = env.robots[0].controller
    ctl.reference_target_quat = DOWNWARD_QUAT.copy()
    adapter = FastWAMTargetAdapter(env)
    before = ctl.reference_target_pos.copy()
    with pytest.raises(SafetyStop, match="workspace"):
        adapter.step([.5,0,1.1,0,0,0,-1])
    assert np.array_equal(ctl.reference_target_pos, before)
    assert env.actions == []


def test_gripper_gates_distant_new_closure_but_preserves_existing_hold_and_arm():
    env = FakeEnv(object_xyz=(0,0,1.))
    adapter = FastWAMTargetAdapter(env)
    adapter.step([0,0,1.,0,0,0,.1])
    env.data.xpos[0] = [.3,0,1.]
    adapter.step([0,0,1.,0,0,0,.1])
    assert env.actions[-1][6] == .1
    _, diag = adapter.step([.02,0,1.,0,0,0,.2])
    assert diag['gripper_closure_blocked']
    assert env.actions[-1][6] == .1
    assert env.robots[0].controller.reference_target_pos[0] == .02
    adapter.step([0,0,1.,0,0,0,-1])  # opening always allowed


def test_stationary_unreachable_target_stops_without_dropping_commands():
    env = FakeEnv()
    def no_motion(action):
        env.actions.append(action.copy())
        return None, 0, False, {}
    env.step = no_motion
    adapter = FastWAMTargetAdapter(env, max_stall_steps=2)
    command = [.08,0,1.,0,0,0,-1]
    for _ in range(3):
        _, diag = adapter.step(command)
        assert diag['state'] == 'policy_target'
    with pytest.raises(SafetyStop, match="stall"):
        adapter.step(command)
    assert len(env.actions) == 3


def test_conversion_and_export_fold_in_before_and_during_resets(tmp_path):
    path = make_v3(tmp_path / 'episode.hdf5', steps=34)
    with h5py.File(path, 'r+') as h:
        h.attrs['controller_reset_events_recorded'] = True
        h['action'][:] = 0
        h['action'][:, 0] = .01
        h['action'][:, 6] = -1
        h['eef_pose'][:, :3] = [0,0,1.]
        h['eef_pose'][:, 3:] = DOWNWARD_QUAT
        h['eef_pose'][2, :3] = [.1,0,1.]
        h['eef_pose'][3, :3] = [.2,0,1.]
        s = h.require_group('state')
        s.attrs['initial_reference_target_pos'] = [0,0,1.]
        s.attrs['initial_reference_target_quat'] = DOWNWARD_QUAT
        before = np.zeros(34, int)
        before[2] = 1
        during = np.zeros(34, int)
        during[2] = 1
        s.create_dataset('controller_reset_before_action', data=before)
        s.create_dataset('controller_reset_during_action', data=during)
        commands = read_target_actions(h)
        assert np.allclose(commands[:4,0], [.003,.006,.103,.203])
        assert np.allclose(commands[:,3:6], 0)
        references=read_reference_observations(h)
        assert np.allclose(references[:4,0],[0.,.003,.006,.2])
        assert references[2,0] != commands[2,0]  # current reference has no next-action reset oracle
        offsets=read_eef_offset_actions(h)
        assert np.allclose(np.asarray([eef_offset_to_target(o,p) for o,p in
                                      zip(offsets,h['eef_pose'][:-1])]),commands)
        h.create_dataset('joint_velocity',data=np.zeros_like(h['joint']))
    report = export_lerobot_v3([path], tmp_path/'export', image_size=32,
                              writer_cls=FakeWriter, action_space=TARGET_ACTION_SPACE)
    assert report['action_space'] == TARGET_ACTION_SPACE
    assert np.allclose(FakeWriter.instance.episodes[0][2]['action'], commands[2])
    offset_report=export_lerobot_v3([path],tmp_path/'offset_export',image_size=32,
        writer_cls=FakeWriter,action_space=EEF_OFFSET_ACTION_SPACE,state_space=EEF_STATE_SPACE)
    assert 'offsets' in offset_report['action_semantics']
    assert offset_report['controller_observations']['coordinates']==EEF_OFFSET_ACTION_SPACE
    assert np.allclose(FakeWriter.instance.episodes[0][2]['action'],offsets[2])
    with h5py.File(path, 'r+') as h:
        h.attrs['controller_reset_events_recorded'] = False
    with pytest.raises(ValueError, match='reset events'):
        export_lerobot_v3([path], tmp_path/'bad', image_size=32,
                          writer_cls=FakeWriter, action_space=TARGET_ACTION_SPACE)
