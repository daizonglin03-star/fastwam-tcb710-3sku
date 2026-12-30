"""The uploaded rattan basket replaces the former yellow basket prop."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from autoarm.rattan_basket_assets import RATTAN_POS
from autoarm.tcb710_model import build_xml


def test_rattan_basket_replaces_yellow_prop_and_sits_on_table():
    root = ET.fromstring(build_xml())
    assert root.find('.//mesh[@name="basket_22_mesh"]') is None
    assert root.find('.//mesh[@name="rattan_basket_mesh"]') is not None
    basket = root.find('.//body[@name="Basket"]')
    assert basket is not None and basket.find('freejoint') is None
    assert basket.get('pos') == '%.12g %.12g %.12g' % RATTAN_POS

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    visual = model.geom('rattan_basket_visual')
    mesh = model.mesh(int(visual.dataid[0]))
    vertices = model.mesh_vert[int(mesh.vertadr[0]):int(mesh.vertadr[0] + mesh.vertnum[0])]
    world = vertices @ data.geom_xmat[visual.id].reshape(3, 3).T + data.geom_xpos[visual.id]
    assert np.ptp(world, axis=0)[2] < 0.10
    assert world[:, 2].min() > 0.739
    assert world[:, 2].max() < 0.83
