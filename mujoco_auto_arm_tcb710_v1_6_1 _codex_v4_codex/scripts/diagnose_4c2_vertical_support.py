#!/usr/bin/env python3
"""Read-only signed Z support audit for a recorded 4C2 grip Episode.

The 20 Hz saved states are replayed with mj_forward. The reconstructed solver
forces are sample estimates, NOT an accurate integral over 2.5 ms substeps.
MuJoCo contact normal points from geom1 to geom2; mj_contactForce is the force
on geom2, so when the Can is geom1 the world force must be negated.

Usage:
  python scripts/diagnose_4c2_vertical_support.py outputs/tcb710_gripforce_test003 \
      --out outputs/grip_vertical_audit_test003
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def can_contact_force_world(mj, model, data, k, can_geom):
    """Signed contact force on Can in world coordinates, for contact index k."""
    contact = data.contact[k]
    if int(can_geom) not in (int(contact.geom1), int(contact.geom2)):
        return None
    force = np.zeros(6, dtype=float)
    mj.mj_contactForce(model, data, k, force)
    contact_frame = np.asarray(contact.frame, dtype=float).reshape(3, 3)
    world_force_on_geom2 = contact_frame.T @ force[:3]
    return (world_force_on_geom2 if int(contact.geom2) == int(can_geom)
            else -world_force_on_geom2)


def run(episode, output, *, tail=18):
    import mujoco as mj
    from autoarm.tcb710_model import build_xml
    from autoarm.gripper_4c2 import FINGER_CONTACT_NAMES

    episode, output = Path(episode).resolve(), Path(output).resolve()
    if episode == output or episode in output.parents:
        raise ValueError('The audit output must not overwrite the recorded Episode')
    src = episode / 'physics_states.npz'
    if not src.is_file():
        raise FileNotFoundError(f'Physics trace missing: {src}')
    from autoarm.tcb710_model import scene_kwargs_from_episode
    model = mj.MjModel.from_xml_string(build_xml(**scene_kwargs_from_episode(episode)))
    data = mj.MjData(model)
    def lookup(kind, name):
        j = int(mj.mj_name2id(model, kind, name))
        if j < 0:
            raise ValueError(f'Missing MuJoCo {name}')
        return j
    can_geom = lookup(mj.mjtObj.mjOBJ_GEOM, 'can_geom')
    can_body = lookup(mj.mjtObj.mjOBJ_BODY, 'Can')
    eef_site = lookup(mj.mjtObj.mjOBJ_SITE, 'eef_site')
    pads = {name: lookup(mj.mjtObj.mjOBJ_GEOM, name)
            for name in FINGER_CONTACT_NAMES}
    weight = float(model.body_mass[can_body] * abs(model.opt.gravity[2]))

    with np.load(src, allow_pickle=False) as packed:
        required = ('qpos', 'qvel', 'ctrl', 'sim_time_s', 'control_step')
        for field in required:
            if field not in packed.files:
                raise ValueError(f'Physics trace missing: {field}')
        saved = {name: np.asarray(packed[name]).copy() for name in required}
        if 'qacc_warmstart' in packed.files:
            saved['qacc_warmstart'] = np.asarray(packed['qacc_warmstart']).copy()
    n = len(saved['control_step'])
    if (saved['qpos'].shape != (n, model.nq) or
            saved['qvel'].shape != (n, model.nv) or
            saved['ctrl'].shape != (n, model.nu)):
        raise ValueError('Saved state array incompatible with robot model')
    if not np.array_equal(saved['control_step'], np.arange(n)):
        raise ValueError('Missing/duplicate control steps in trace')
    rows = []
    for i in range(n):
        data.qpos[:] = saved['qpos'][i]
        data.qvel[:] = saved['qvel'][i]
        data.ctrl[:] = saved['ctrl'][i]
        data.time = float(saved['sim_time_s'][i])
        if 'qacc_warmstart' in saved:
            data.qacc_warmstart[:] = saved['qacc_warmstart'][i]
        mj.mj_forward(model, data)
        pad_z = {name: 0.0 for name in pads}
        pad_n = {name: 0.0 for name in pads}
        other_z = 0.0
        contact_heights = []
        for k in range(int(data.ncon)):
            c = data.contact[k]
            vec = can_contact_force_world(mj, model, data, k, can_geom)
            if vec is None:
                continue
            name = next((nm for nm, gid in pads.items()
                         if gid in (int(c.geom1), int(c.geom2))), None)
            if name is None:
                other_z += float(vec[2])
            else:
                pad_z[name] += float(vec[2])
                f = np.zeros(6, dtype=float)
                mj.mj_contactForce(model, data, k, f)
                pad_n[name] += max(0, float(f[0]))
                contact_heights.append(float(np.asarray(c.pos)[2]))
        can_z = float(data.xpos[can_body][2])
        rows.append(dict(step=i, time_s=float(data.time),
            can_z_m=can_z, eef_z_m=float(data.site_xpos[eef_site][2]),
            left_normal_n=pad_n[FINGER_CONTACT_NAMES[1]],
            right_normal_n=pad_n[FINGER_CONTACT_NAMES[0]],
            left_upward_force_n=pad_z[FINGER_CONTACT_NAMES[1]],
            right_upward_force_n=pad_z[FINGER_CONTACT_NAMES[0]],
            pad_upward_force_sum_n=sum(pad_z.values()),
            other_contact_upward_n=other_z,
            can_weight_n=weight,
            pad_contact_mean_z_m=(float(np.mean(contact_heights))
                                   if contact_heights else float('nan')),
            pad_contact_relative_can_z_m=(float(np.mean(contact_heights))-can_z
                                           if contact_heights else float('nan'))))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'vertical_support_timeline.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tail = int(tail)
    if tail < 1:
        raise ValueError('--tail must be >= 1')
    focus = rows[-tail:]
    summary = dict(episode=str(episode), model_name='TCB710+4C2',
                   samples=n, weight_n=weight, tail_n=len(focus),
                   tail_mean_pad_upward_force_n=float(np.mean([
                       r['pad_upward_force_sum_n'] for r in focus])),
                   last_sample=rows[-1],
                   caveat='mj_forward reconstructs sampled 20 Hz solver forces; '
                          'not the true 2.5 ms substep force history.')
    (output / 'vertical_support_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('[4C2 VERTICAL] samples=%d can_weight=%.4fN' % (n, weight))
    print(' step    t_s  left_zN right_zN   sum_zN    can_z   eef_z contact_rel_can_z_mm')
    for r in focus:
        print('%5d %6.2f %+8.3f %+8.3f %+8.3f %8.4f %8.4f %8.2f' % (
            r['step'], r['time_s'], r['left_upward_force_n'],
            r['right_upward_force_n'], r['pad_upward_force_sum_n'],
            r['can_z_m'], r['eef_z_m'], 1000*r['pad_contact_relative_can_z_m']))
    print('[4C2 VERTICAL] saved:', output)
    return summary


def main():
    parser = argparse.ArgumentParser(description='Audit signed vertical support from 4C2 pads')
    parser.add_argument('episode')
    parser.add_argument('--out', required=True)
    parser.add_argument('--tail', type=int, default=18)
    args = parser.parse_args()
    run(args.episode, args.out, tail=args.tail)


if __name__ == '__main__':
    main()
