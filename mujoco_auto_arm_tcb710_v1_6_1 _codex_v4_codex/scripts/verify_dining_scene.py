#!/usr/bin/env python3
"""Run real old/new grab tasks, compare physics and camera visibility by name."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoarm.config import load
from autoarm.executor import AutoExecutor, configure_world
from autoarm.physics_trace import model_signature
from autoarm.sim_env import can_in_bin, get_can_pos
from autoarm.tcb710_env import TCB710Env


class TrackedExecutor(AutoExecutor):
    def snapshot(self):
        return {'qpos': self.env.data.qpos.copy(), 'qvel': self.env.data.qvel.copy(),
                'ctrl': self.env.data.ctrl.copy(), 'time': float(self.env.data.time)}

    def begin(self):
        super().begin()
        self.states = [self.snapshot()]
        self.actions = []

    def _step(self, action):
        self.actions.append(np.asarray(action).copy())
        obs = super()._step(action)
        self.states.append(self.snapshot())
        return obs


def task(profile, seed):
    cfg = load(Path(__file__).resolve().parents[1] / 'configs/tcb710_realsense_fast.json')
    s = cfg['simulation']
    np.random.seed(seed)
    with patch.object(TCB710Env, '_camera', return_value=np.zeros((480, 640, 3), np.uint8)):
        env = TCB710Env(environment_profile=profile, camera_width=640, camera_height=480,
            **{k: s[k] for k in ('contact_profile', 'wrist_camera_profile', 'external_camera_profile',
                                'gripper_collision_profile', 'arm_motion_profile', 'collision_guard',
                                'object_scene')})
        ex = TrackedExecutor(env, render=False, playback_rate=0, **cfg['motion'])
        ex.reset()
        configure_world(env, cfg)
        ex.refresh_obs()
        ex.begin()
        stages = {}
        try:
            for skill in cfg['task']['skills']:
                if not ex.execute(skill):
                    raise AssertionError('%s failed in %s' % (skill, profile))
                stages[skill] = ex.steps
            assert can_in_bin(env), 'Object did not reach basket'
        except BaseException:
            env.close()
            raise
        result = {'steps': ex.steps, 'sim_seconds': float(env.data.time), 'success': True,
                  'object_xyz': get_can_pos(env).astype(float).tolist(), 'stage_end_steps': stages,
                  'model_signature': model_signature(env.sim)}
        return env, ex.states, np.array(ex.actions), result


def restore(env, state):
    for name in ('qpos', 'qvel', 'ctrl'):
        getattr(env.data, name)[:] = state[name]
    env.data.time = state['time']
    mj.mj_forward(env.model, env.data)


def semantic_image(renderer, env, state, camera, names):
    restore(env, state)
    renderer.enable_segmentation_rendering()
    renderer.update_scene(env.data, camera=camera)
    seg = renderer.render()
    renderer.disable_segmentation_rendering()
    lookup = np.zeros(env.model.ngeom, np.int32)
    for i in range(env.model.ngeom):
        lookup[i] = names.get(env.model.geom(i).name, 0)
    out = np.zeros(seg.shape[:2], np.int32)
    mask = (seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
    out[mask] = lookup[seg[..., 0][mask]]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='outputs/warm_dining_preview')
    parser.add_argument('--seed', type=int, default=20261020)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    old = new = None
    try:
        old, old_states, old_actions, baseline = task('legacy', args.seed)
        new, new_states, new_actions, furnished = task('warm_dining', args.seed)
        assert len(old_states) == len(new_states)
        delta = {k: float(np.max(np.abs(np.array([s[k] for s in old_states]) -
                                       np.array([s[k] for s in new_states]))))
                 for k in ('qpos', 'qvel', 'ctrl')}
        delta['action'] = float(np.max(np.abs(old_actions-new_actions)))
        assert max(delta.values()) <= 1e-12, delta
        names = {}
        for i in range(old.model.ngeom):
            name = old.model.geom(i).name
            if name not in ('ground', 'table') and not name.startswith('laila_chair'):
                names[name] = len(names)+1
        samples = sorted({0, *range(0, baseline['steps']+1, 20),
                          *baseline['stage_end_steps'].values()})
        visibility = []
        with mj.Renderer(old.model, height=480, width=640) as r0, \
             mj.Renderer(new.model, height=480, width=640) as r1:
            for step in samples:
                for camera in ('agentview', 'robot0_eye_in_hand'):
                    a = semantic_image(r0, old, old_states[step], camera, names)
                    b = semantic_image(r1, new, new_states[step], camera, names)
                    changed = int(np.count_nonzero(a != b))
                    visibility.append({'step': step, 'camera': camera, 'changed_task_pixels': changed})
            assert not any(v['changed_task_pixels'] for v in visibility), visibility
        restore(new, new_states[0])
        with mj.Renderer(new.model, height=960, width=1280) as renderer:
            for camera in ('room_overview', 'room_detail', 'agentview', 'robot0_eye_in_hand'):
                renderer.update_scene(new.data, camera=camera)
                Image.fromarray(renderer.render()).save(out / (camera+'.png'))
        with mj.Renderer(new.model, height=480, width=640) as renderer:
            for stage, step in furnished['stage_end_steps'].items():
                restore(new, new_states[step])
                for camera in ('agentview', 'robot0_eye_in_hand'):
                    renderer.update_scene(new.data, camera=camera)
                    Image.fromarray(renderer.render()).save(out / ('%s_%s.png' % (stage.lower(), camera)))
        report = {'baseline': baseline, 'warm_dining': furnished, 'max_abs_difference': delta,
                  'visibility_samples': visibility, 'seed': args.seed,
                  'note': 'RGB lighting/background changes are intentional; task segmentation is compared.'}
        (out / 'validation.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({'baseline': baseline, 'warm_dining': furnished,
                          'max_abs_difference': delta, 'visibility_checks': len(visibility)}, indent=2))
    finally:
        if old is not None:
            old.close()
        if new is not None:
            new.close()


if __name__ == '__main__':
    main()
