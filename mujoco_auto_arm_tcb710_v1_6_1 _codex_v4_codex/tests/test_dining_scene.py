"""Room decoration preserves the task dynamics and recorded scene selection."""
import copy
import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from autoarm.config import DEFAULT, validate
from autoarm.tcb710_model import build_xml, scene_kwargs_from_episode


def test_furnishing_has_no_dofs_or_contact_geometry_and_preserves_physical_parameters():
    old = mj.MjModel.from_xml_string(build_xml())
    new = mj.MjModel.from_xml_string(build_xml(environment_profile='warm_dining'))
    for key in ('nq', 'nv', 'nu', 'nbody', 'neq', 'njnt'):
        assert getattr(old, key) == getattr(new, key)
    for key in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'qpos0',
                'jnt_range', 'dof_damping', 'dof_armature', 'actuator_gainprm'):
        np.testing.assert_array_equal(getattr(old, key), getattr(new, key))
    for i in range(new.ngeom):
        g = new.geom(i)
        if g.name.startswith('home_'):
            assert g.contype[0] == g.conaffinity[0] == 0
    for i in range(old.ngeom):
        g0, g1 = old.geom(i), new.geom(old.geom(i).name)
        for key in ('pos', 'quat', 'type', 'friction', 'contype', 'conaffinity', 'solref', 'solimp'):
            np.testing.assert_array_equal(getattr(g0, key), getattr(g1, key))
        # Infinite-plane dimensions affect visible extent only.
        if g0.name != 'ground':
            np.testing.assert_array_equal(g0.size, g1.size)
    for camera in ('agentview', 'robot0_eye_in_hand'):
        a, b = old.camera(camera), new.camera(camera)
        for key in ('pos', 'quat', 'fovy'):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    assert old.stat.extent == new.stat.extent
    assert old.vis.map.znear == new.vis.map.znear
    assert old.vis.map.zfar == new.vis.map.zfar


def test_legacy_scene_selection_and_room_profile_validation(tmp_path):
    summary = tmp_path / 'episode_summary.json'
    summary.write_text(json.dumps({'config': {'simulation': {'object_scene': 'products'}}}))
    assert scene_kwargs_from_episode(tmp_path)['environment_profile'] == 'legacy'
    summary.write_text(json.dumps({'config': {'simulation': {'environment_profile': 'warm_dining'}}}))
    assert scene_kwargs_from_episode(tmp_path)['environment_profile'] == 'warm_dining'
    cfg = copy.deepcopy(DEFAULT)
    cfg['simulation']['environment_profile'] = 'missing'
    with pytest.raises(ValueError, match='environment_profile'):
        validate(cfg)
    with pytest.raises(ValueError, match='environment profile'):
        build_xml(environment_profile='missing')
    cfg['simulation'].update(robot='Panda', environment_profile='warm_dining')
    with pytest.raises(ValueError, match='TCB710'):
        validate(cfg)


def test_legacy_model_does_not_reference_room_assets():
    root = ET.fromstring(build_xml(environment_profile='legacy'))
    assert not any(g.get('name', '').startswith('home_') for g in root.findall('.//geom'))
