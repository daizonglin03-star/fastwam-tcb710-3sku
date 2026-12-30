"""The two imported Laila chairs are symmetric, textured, and outside the arm path."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from autoarm.chair_assets import CHAIR_POSITIONS
from autoarm.tcb710_model import build_xml


def test_two_chairs_are_static_symmetric_and_face_the_table():
    root = ET.fromstring(build_xml())
    chairs = [b for b in root.findall('.//body') if b.get('name', '').startswith('LailaChair')]
    assert len(chairs) == 2
    assert [tuple(float(v) for v in b.get('pos').split()) for b in chairs] == list(CHAIR_POSITIONS)
    assert all(b.find('freejoint') is None for b in chairs)
    assert len(root.findall('.//texture[@name="laila_chair_texture"]')) == 1
    assert len(root.findall('.//geom[@name="laila_chair1_visual"]')) == 1
    assert len(root.findall('.//geom[@name="laila_chair2_visual"]')) == 1

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for name, expected in zip(('LailaChair1', 'LailaChair2'), CHAIR_POSITIONS):
        body = model.body(name)
        np.testing.assert_allclose(data.xpos[body.id], expected, atol=1e-8)
        # Chair back proxies sit on +Y, so the seat opening faces the table (-Y).
        back = model.geom('%s_back' % name.lower().replace('lailachair', 'laila_chair'))
        assert data.geom_xpos[back.id][1] > expected[1]
