"""CPU FakeEnv safety/IK API contract; not a substitute for real physics."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def load_adapter():
    # Test the existing adapter in the simulator project. Never patch it here.
    path = Path(__file__).resolve().parents[1] / 'autoarm/fastwam_ik_adapter.py'
    if not path.is_file():
        path = None
    if path is None:
        pytest.skip('Place tests in simulator root/tests/ to run against real adapter')
    spec = importlib.util.spec_from_file_location('fastwam_ik_adapter_under_test', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class FakeController:
    user_sensitivity = 0.3
    def __init__(self, env):
        self.env = env
        self.reference_target_pos = env.eef.copy()
        self.reset_count = 0
    def reset_goal(self):
        self.reference_target_pos = self.env.eef.copy()
        self.reset_count += 1


class FakeEnv:
    def __init__(self, object_xyz=(.2, 0, 1.0)):
        self.eef = np.array([0., 0., 1.])
        self.action_spec = (np.full(7, -1.), np.full(7, 1.))
        self._can_body = 0
        self.data = SimpleNamespace(xpos=np.array([object_xyz]))
        self.robots = [SimpleNamespace(controller=FakeController(self))]
        self.actions = []
    def _eef_pose(self):
        return self.eef.copy(), np.array([0, 0, 0, 1.])
    def step(self, a):
        c = self.robots[0].controller
        self.actions.append(np.asarray(a).copy())
        c.reference_target_pos += c.user_sensitivity * a[:3]
        self.eef += (c.reference_target_pos - self.eef) * 0.5
        return None, 0, False, {'collision_guard': {'blocked': False}}


def test_policy_raw7_passes_without_caps_while_gap_is_small():
    adapter_mod = load_adapter()
    e = FakeEnv()
    a = adapter_mod.FastWAMIKAdapter(e, mode='policy')
    raw = np.array([.05, -.07, .04, -.03, .2, -.4, -.5])
    _, diag = a.step(raw, gripper_authorized=True)
    assert diag['state'] == 'policy_command'
    assert diag['arm_action_unchanged']
    assert np.array_equal(e.actions[-1][:6], raw[:6])
    assert e.actions[-1][6] == -1.0  # far, keep open
    assert diag['reset_before'] == 0


def test_policy_gripper_is_allowed_only_near_object():
    adapter_mod = load_adapter()
    e = FakeEnv(object_xyz=(.03, 0, 1.0))
    a = adapter_mod.FastWAMIKAdapter(e, mode='policy')
    raw = np.array([0, 0, 0, 0, 0, 0, -.4])
    _, diag = a.step(raw, gripper_authorized=True)
    assert diag['gripper_gate_enabled']
    assert e.actions[-1][6] == -.4


def test_tracking_hold_does_not_add_reference_delta():
    adapter_mod = load_adapter()
    e = FakeEnv()
    a = adapter_mod.FastWAMIKAdapter(e, mode='policy', max_hold_steps=2)
    e.robots[0].controller.reference_target_pos += np.array([0.08, 0, 0])
    raw = np.array([.1, .2, 0, 0, 0, 0, -1.])
    _, diag = a.step(raw)
    assert diag['state'] == 'tracking_hold'
    assert np.all(e.actions[-1][:6] == 0)
    assert np.isclose(e.robots[0].controller.reference_target_pos[0], 0.08)


def test_workspace_guard_stops_before_env_step():
    adapter_mod = load_adapter()
    e = FakeEnv()
    a = adapter_mod.FastWAMIKAdapter(e, mode='policy', max_radius_m=.1)
    raw = np.array([1., 0, 0, 0, 0, 0, -1.])
    with pytest.raises(adapter_mod.SafetyStop, match='workspace'):
        a.step(raw)
    assert e.actions == []


def test_expert_mode_proves_action_exact_when_reset_restored():
    adapter_mod = load_adapter()
    e = FakeEnv()
    a = adapter_mod.FastWAMIKAdapter(e, mode='expert')
    raw = np.array([.02, -.03, .1, 0, 0, -.1, .3])
    _, diag = a.step(raw, reset_before=1, expected_during=0)
    assert np.array_equal(e.actions[-1], raw)
    assert diag['reset_before'] == 1 and diag['reset_during'] == 0
    assert e.robots[0].controller.reset_count == 1
