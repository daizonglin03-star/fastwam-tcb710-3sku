"""Imported artwork, free-body physics and compatibility with recorded scenes."""
import json
import xml.etree.ElementTree as ET
from unittest.mock import patch

import mujoco as mj
import numpy as np
import pytest

from autoarm.config import load
from autoarm.product_assets import PRODUCTS
from autoarm.sim_env import get_can_half_size
from autoarm.tcb710_env import TCB710Env
from autoarm.tcb710_model import build_xml, scene_kwargs_from_episode


def test_default_scene_has_three_textured_free_boxes_without_a_cylinder():
    root = ET.fromstring(build_xml())
    assert load()['simulation']['object_scene'] == 'products'
    assert not root.findall('.//geom[@type="cylinder"]')
    assert len(root.findall('.//freejoint')) == 3
    assert len(root.findall('.//texture')) == 4  # three products + chair atlas
    for product in PRODUCTS:
        visual = root.find('.//geom[@name="%s_visual"]' % product.key)
        assert visual is not None and visual.get('material') == product.key + '_material'


def test_visual_meshes_match_collision_boxes_and_settle_on_the_table():
    model = mj.MjModel.from_xml_string(build_xml())
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    sizes = ((.06, .04, .11), (.05, .03, .09), (.06, .04, .11))
    collision_ids = []
    for i, (product, size) in enumerate(zip(PRODUCTS, sizes)):
        body = model.body('Can' if i == 0 else product.key)
        collision = model.geom('can_geom' if i == 0 else product.key + '_collision')
        visual = model.geom(product.key + '_visual')
        collision_ids.append(collision.id)
        np.testing.assert_allclose(collision.size, np.array(size) / 2)
        np.testing.assert_allclose(body.mass, .08)
        # MuJoCo recenters mesh vertices in their principal frame. Check the
        # compiled transform as well as the original asset dimensions.
        mesh = model.mesh(int(visual.dataid[0]))
        vertices = model.mesh_vert[int(mesh.vertadr[0]):int(mesh.vertadr[0]+mesh.vertnum[0])]
        vertices = vertices @ data.geom_xmat[visual.id].reshape(3, 3).T + data.geom_xpos[visual.id]
        np.testing.assert_allclose(vertices.max(axis=0)-vertices.min(axis=0), size, atol=1e-7)
        np.testing.assert_allclose((vertices.max(axis=0)+vertices.min(axis=0))/2,
                                   data.xpos[body.id], atol=1e-7)
    # Freeze robot joints only, and let all three products fall under gravity.
    for _ in range(400):
        data.qpos[:13] = model.qpos0[:13]
        data.qvel[:13] = 0
        mj.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    for i, (product, size) in enumerate(zip(PRODUCTS, sizes)):
        body = model.body('Can' if i == 0 else product.key)
        np.testing.assert_allclose(data.xpos[body.id][:2], product.xy, atol=1e-4)
        # The scene's existing soft contact settings allow millimeter-scale
        # penetration at rest; check support rather than requiring hard contact.
        assert abs(data.xpos[body.id][2] - size[2]/2 - .74) < .002
        assert any({int(c.geom1), int(c.geom2)} == {collision_ids[i], model.geom('table').id}
                   for c in data.contact)


def test_primary_object_bounds_reset_and_recorded_scene_selection(tmp_path):
    with patch.object(TCB710Env, '_camera', return_value=np.zeros((128,128,3), np.uint8)):
        env = TCB710Env(camera_width=128, camera_height=128)
        try:
            assert len(env.objects) == 3
            assert [o.asset_name for o in env.objects] == [p.key for p in PRODUCTS]
            np.testing.assert_allclose(get_can_half_size(env), [.03, .02, .055])
            initial = env.data.qpos.copy()
            for obj in env.objects:
                pose = env.sim.data.get_joint_qpos(obj.joints[0])
                pose[2] += .2
                env.sim.data.set_joint_qpos(obj.joints[0], pose)
            env.reset()
            np.testing.assert_array_equal(env.data.qpos, initial)
            signature = env.sim.model.get_xml()
            assert 'PRODUCTS_PORTABLE_ASSET_ROOT' in signature
            assert str(PRODUCTS[0].directory.parent) not in signature
        finally:
            env.close()
    summary = tmp_path / 'episode_summary.json'
    summary.write_text(json.dumps({'config': {'simulation': {}}}))
    assert scene_kwargs_from_episode(tmp_path)['object_scene'] == 'can'
    summary.write_text(json.dumps({'config': {'simulation': {'object_scene': 'products'}}}))
    assert scene_kwargs_from_episode(tmp_path)['object_scene'] == 'products'
    legacy = ET.fromstring(build_xml(object_scene='can'))
    assert legacy.find('.//geom[@name="can_geom"]').get('type') == 'cylinder'
    assert len(legacy.findall('.//freejoint')) == 1
    with pytest.raises(ValueError, match='Unknown object scene'):
        build_xml(object_scene='missing')
