#!/usr/bin/env python3
"""Render BOTH camera views directly from an existing TCB710 Episode's physics.

No controller steps are re-run and the source Episode is never overwritten.
Unlike schematic CAD projections these are REAL MuJoCo RGB renderings from the
saved qpos/qvel/time. Optional --all-frames creates a new 20Hz HEVC wrist video
and every-5-step native PNGs. Output is VIEW-ONLY DERIVED DATA, not an Episode.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _with_camera_removed(scene_xml):
    node = ET.fromstring(scene_xml)
    matches = node.findall('.//camera[@name="robot0_eye_in_hand"]')
    if len(matches) != 1:
        raise RuntimeError('Scene must contain precisely one wrist camera')
    # Preserve every physics-relevant XML attribute/element, excluding ONLY
    # the pose/FOV of the requested wrist camera.
    matches[0].attrib.clear()
    matches[0].set('name', 'robot0_eye_in_hand')
    return ET.tostring(node, encoding='unicode')


def check_camera_only_diff(xml_old, xml_new):
    if _with_camera_removed(xml_old) != _with_camera_removed(xml_new):
        raise RuntimeError('Refusing compare: MJCF changed beyond wrist camera')


def _interesting_steps(episode, max_index):
    timeline = episode / 'skill_timeline.csv'
    if not timeline.exists():
        return sorted(set(round(max_index*v) for v in (0, .25, .5, .75, 1)))
    with timeline.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    by_name = {r['name']:r for r in rows}
    steps = {0, max_index}
    for skill in ('GRASP', 'LIFT', 'TRANSFER'):
        if skill not in by_name:
            continue
        row=by_name[skill]
        a=int(row['start_step']); b=int(row['end_step'])
        if skill == 'GRASP':
            steps.update((a, a+(b-a)//2, b))
        else:
            steps.add(b)
    return sorted(max(0, min(max_index, s)) for s in steps)


def _label(panel, tag):
    import cv2
    rgb=np.asarray(panel, dtype=np.uint8)
    bgr=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (0,0), (bgr.shape[1],32), (12,19,29),-1)
    cv2.putText(bgr,tag,(12,23),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),2,cv2.LINE_AA)
    return bgr


def _write_rgb_png(path, frame, cv2):
    bgr=cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    ok,encoded=cv2.imencode('.png',bgr,[cv2.IMWRITE_PNG_COMPRESSION,3])
    if not ok:
        raise RuntimeError('Cannot encode '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(encoded.tobytes())
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


def _apply_trace(mj, model, data, arrays, step):
    """Same MuJoCo state dimensions as the original Episode; no dynamics."""
    for k in ('qpos','qvel','act'):
        src=arrays[k][step]
        target=getattr(data,k)
        if target.shape != src.shape:
            raise ValueError('Physics state shape mismatch: %s %s vs %s' %
                             (k,src.shape,target.shape))
        target[:]=src
    data.time=float(arrays['sim_time_s'][step])
    for k in ('ctrl','mocap_pos','mocap_quat','userdata',
              'qacc_warmstart','qfrc_applied','xfrc_applied'):
        if k not in arrays or not hasattr(data,k):
            continue
        target=getattr(data,k)
        if target.shape==arrays[k][step].shape:
            target[:]=arrays[k][step]
    mj.mj_forward(model,data)


def generate(source, dest, requested_steps=None, all_frames=False, limit=None, profile='gripper_wide'):
    import cv2
    import mujoco as mj
    from autoarm.tcb710_model import build_xml, scene_kwargs_from_episode
    from autoarm.capture import HEVCStream, probe_hevc_tools

    source=Path(source).expanduser().resolve()
    dest=Path(dest).expanduser().resolve()
    if dest.exists():
        raise FileExistsError('Output already exists; refusing overwrite: '+str(dest))
    if not (source/'physics_states.npz').is_file():
        raise FileNotFoundError('Source must contain physics_states.npz: '+str(source))
    meta=json.loads((source/'episode_summary.json').read_text(encoding='utf-8'))
    if meta.get('robot') != 'TCB710':
        raise ValueError('This camera patch only applies to TCB710+4C2 Episodes')
    cfg=meta.get('config',{})
    sim=cfg.get('simulation',{})
    contact=sim.get('contact_profile', 'baseline')
    resolution=(sim.get('camera_width'),sim.get('camera_height'))
    if resolution != (640,480):
        raise ValueError('Expected native 640x480 Episode; found '+str(resolution))
    from autoarm.gripper_4c2 import WRIST_CAMERA_PROFILES
    from autoarm.realsense_mount import STEP_CAMERA_PROFILES
    if profile in STEP_CAMERA_PROFILES or sim.get('wrist_camera_profile') in STEP_CAMERA_PROFILES:
        raise ValueError('STEP camera changes the physical assembly; record a new Episode '
                         'with configs/tcb710_realsense_fast.json instead of an optical-only preview')
    if profile not in WRIST_CAMERA_PROFILES or profile == 'legacy':
        raise ValueError('Preview target must be gripper_wide or gripper_upright')
    recorded_camera=sim.get('wrist_camera_profile', 'legacy')
    if recorded_camera == profile:
        raise ValueError('Source Episode already has requested wrist camera: '+profile)
    scene_kwargs=scene_kwargs_from_episode(source)
    old_xml=build_xml(**scene_kwargs)
    new_xml=build_xml(**dict(scene_kwargs, wrist_camera_profile=profile))
    check_camera_only_diff(old_xml,new_xml)

    with np.load(source/'physics_states.npz',allow_pickle=False) as z:
        arrays={name:np.array(z[name]) for name in z.files}
    if not {'qpos','qvel','act','sim_time_s','control_step'} <= arrays.keys():
        raise ValueError('Missing saved numeric MuJoCo state arrays')
    n=int(len(arrays['sim_time_s']))
    if not np.array_equal(arrays['control_step'],np.arange(n)):
        raise ValueError('Non-consecutive Episode physics control steps')
    if abs(arrays['sim_time_s'][-1]-float(meta.get('sim_elapsed_s',arrays['sim_time_s'][-1])))>1.0:
        # This check is intentionally loose because some Episodes include
        # terminal hold frames outside the task's scored elapsed time.
        raise ValueError('Source Episode timestamps disagree with summary')
    steps=(sorted(set(int(s) for s in requested_steps))
           if requested_steps is not None else _interesting_steps(source,n-1))
    if any(s<0 or s>=n for s in steps):
        raise ValueError('Preview control step outside 0..%d'%(n-1))

    model_old=mj.MjModel.from_xml_string(old_xml)
    model_new=mj.MjModel.from_xml_string(new_xml)
    if (model_old.nq,model_old.nv,model_old.nu,model_old.na) != (model_new.nq,model_new.nv,model_new.nu,model_new.na):
        raise RuntimeError('Camera update unexpectedly changed MuJoCo physics dimensions')
    data_old=mj.MjData(model_old)
    data_new=mj.MjData(model_new)
    if arrays['qpos'].shape[1]!=model_old.nq or arrays['qvel'].shape[1]!=model_old.nv:
        raise ValueError('Recorded physical state incompatible with current TCB710+4C2 MJCF')
    r_old=r_new=None
    stream=None
    dest.mkdir(parents=True,exist_ok=False)
    compare_tiles=[]
    all_meta=[]
    try:
        r_old=mj.Renderer(model_old,height=480,width=640)
        r_new=mj.Renderer(model_new,height=480,width=640)
        ffprobe=None
        if all_frames:
            ffmpeg,ffprobe,_=probe_hevc_tools()
            stream=HEVCStream(dest,('wrist_upright' if profile=='gripper_upright' else 'wrist_wide'),(640,480),20,26,'veryfast',ffmpeg)
        frames=range(n if limit is None else min(n,limit)) if all_frames else steps
        for step in frames:
            is_preview=step in steps
            if is_preview:
                _apply_trace(mj,model_old,data_old,arrays,step)
                r_old.update_scene(data_old,camera='robot0_eye_in_hand')
                old_frame=r_old.render().copy()
                r_old.update_scene(data_old,camera='agentview')
                external=r_old.render().copy()
                _write_rgb_png(dest/(('wrist_legacy' if recorded_camera=='legacy' else 'wrist_'+recorded_camera)+'_step_%07d.png'%step),old_frame,cv2)
            _apply_trace(mj,model_new,data_new,arrays,step)
            r_new.update_scene(data_new,camera='robot0_eye_in_hand')
            new_frame=r_new.render().copy()
            if is_preview:
                _write_rgb_png(dest/(('wrist_upright' if profile=='gripper_upright' else 'wrist_wide')+'_step_%07d.png'%step),new_frame,cv2)
                tiles=[_label(external,'External | step %d'%step),
                       _label(old_frame,'Recorded Wrist: '+recorded_camera),
                       _label(new_frame,'NEW Wrist: '+profile)]
                # Contact sheets use 320x240 thumbnails, original frames are
                # separately saved at untouched 640x480 native resolution.
                row=cv2.hconcat([cv2.resize(t,(320,240),interpolation=cv2.INTER_AREA)
                                 for t in tiles])
                compare_tiles.append(row)
            if all_frames:
                stream.write(new_frame)
                if step%5==0 or step==n-1:
                    path=dest/'lossless_rgb'/'wrist'/('step_%07d.png'%step)
                    digest=_write_rgb_png(path,new_frame,cv2)
                    all_meta.append({'control_step':step,
                                     'sim_time_s':float(arrays['sim_time_s'][step]),
                                     'wrist_png':str(path.relative_to(dest)),
                                     'wrist_rgb_sha256':digest})
                if step%100==0 or step==(n-1):
                    print('[RENDER] %d/%d'% (step, n-1),flush=True)
        if not compare_tiles:
            raise RuntimeError('No comparison thumbnails were produced; check --steps')
        sheet=cv2.vconcat(compare_tiles)
        cv2.imwrite(str(dest/'wrist_camera_comparison.png'),sheet)
        info=None
        if stream is not None:
            info=stream.finish(ffprobe)
            stream=None
            if not info['verified']:
                raise RuntimeError('HEVC decoded frame count / resolution validation failed')
            (dest/'lossless_rgb'/'wrist'/'frames.jsonl').write_text(
                ''.join(json.dumps(item)+'\n' for item in all_meta),encoding='utf-8')
        report={
            'source_episode':str(source),
            'type':'derived_camera_only_view_not_independent_episode',
            'source_control_samples':n,
            'camera_profiles': [recorded_camera,profile],
            'source_contact_profile':contact,
            'source_gripper_collision_profile':scene_kwargs['gripper_collision_profile'],
            'comparison_steps':steps,
            'native_resolution':[640,480],
            'rendered_full_video':bool(all_frames and (limit is None or limit >= n)),
            'rendered_video_frames':(int(info['frames_recorded']) if info else 0),
            'hevc':info,
            'png_stride_steps':5 if all_frames else None,
            'warning':'Do not count this derived view as another independent training Episode.',
        }
        (dest/'camera_preview_report.json').write_text(
            json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print('[CAMERA PREVIEW] saved',dest/'wrist_camera_comparison.png',flush=True)
        if info is not None:
            print('[CAMERA VIDEO] %s %d frames verified=%s'%
                  (info['file'],info['frames_recorded'],info['verified']),flush=True)
        return report
    except Exception:
        if stream is not None:
            stream.abort()
        raise
    finally:
        if r_old is not None:r_old.close()
        if r_new is not None:r_new.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',required=True,help='Existing successful Episode with physics_states.npz')
    p.add_argument('--out',required=True,help='New directory; never overwrites the Episode')
    p.add_argument('--steps',help='Comma-separated control indices, e.g. 0,49,100,184,229,458')
    p.add_argument('--profile', choices=('gripper_wide','gripper_upright'), default='gripper_wide',
                   help='Camera profile to render, never edits original Episode')
    p.add_argument('--all-frames',action='store_true',help='Re-render entire wrist H265 video and every 5th PNG')
    p.add_argument('--limit',type=int,help='For testing, cap frame render count')
    args=p.parse_args(argv)
    if args.limit is not None and args.limit<1:
        p.error('--limit must be >=1')
    indices=[int(x) for x in args.steps.split(',')] if args.steps else None
    try:
        generate(args.episode,args.out,indices,args.all_frames,args.limit,profile=args.profile)
    except Exception as exc:
        print('[CAMERA PREVIEW ERROR]',type(exc).__name__+':',exc,file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
