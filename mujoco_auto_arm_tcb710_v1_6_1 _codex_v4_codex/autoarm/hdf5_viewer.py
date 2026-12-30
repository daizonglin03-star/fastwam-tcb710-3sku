"""Play recorded RGB or metric depth directly from HDF5."""
from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import ttk

import cv2
import h5py
import numpy as np

from .hdf5_episode import read_episode

DEPTH_DISPLAY_MAX_M = {'external': 2.0, 'wrist': 0.5}


def depth_preview_rgb(depth, maximum_m):
    """Fixed metric display scale; the saved float32 data is never modified."""
    scaled = np.rint(255 * (1 - np.clip(depth / maximum_m, 0, 1))).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[depth == 0] = 0
    return rgb


def play(path, rate=1.0, depth=False):
    if not math.isfinite(rate) or not 0.05 <= rate <= 10:
        raise ValueError('Playback rate must be 0.05..10')
    summary, manifest, _, _, times, _, _ = read_episode(path)
    if depth and not manifest['depth_recorded']:
        raise ValueError('This episode has no depth streams; record a new episode with save_depth=true')
    with h5py.File(path, 'r') as data:
        root = tk.Tk()
        root.title('HDF5 %s | External / Wrist' % ('Depth (m)' if depth else 'RGB'))
        image = ttk.Label(root)
        image.pack()
        status = tk.StringVar()
        ttk.Label(root, textvariable=status).pack()
        state = {'i': 0, 'paused': False, 'deadline': time.monotonic(), 'photo': None}

        def show():
            i = state['i']
            if depth:
                rgb = np.concatenate([depth_preview_rgb(data['cameraDepth/' + camera][i], maximum)
                                      for camera, maximum in DEPTH_DISPLAY_MAX_M.items()], axis=1)
            else:
                rgb = np.concatenate([data['cameraColor/external'][i], data['cameraColor/wrist'][i]], axis=1)
            _, png = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            state['photo'] = tk.PhotoImage(data=png.tobytes(), format='png')
            image.configure(image=state['photo'])
            label = ('Depth: External 0..2m (left) | Wrist 0..0.5m (right); black=invalid'
                     if depth else 'External (left) | Wrist (right)')
            status.set('%s   %d/%d   sim %.2fs   %s   '
                       'Space: pause/resume | Left/Right: step | Esc: close' %
                       (label, i, len(times)-1, times[i], summary['status']))

        def toggle(event=None):
            state['paused'] = not state['paused']
            if state['i'] == len(times)-1 and not state['paused']:
                state['i'] = 0
                show()
            state['deadline'] = time.monotonic()

        def step(delta):
            state['paused'] = True
            state['i'] = max(0, min(len(times)-1, state['i'] + delta))
            show()

        def tick():
            i = state['i']
            if not state['paused'] and i < len(times)-1:
                if time.monotonic() >= state['deadline']:
                    state['i'] += 1
                    state['deadline'] += float(times[i+1]-times[i]) / rate
                    show()
            elif i == len(times)-1:
                state['paused'] = True
            root.after(5, tick)

        root.bind('<space>', toggle)
        root.bind('<Left>', lambda _: step(-1))
        root.bind('<Right>', lambda _: step(1))
        root.bind('<Escape>', lambda _: root.destroy())
        show()
        state['deadline'] += float(times[1]-times[0]) / rate if len(times) > 1 else 0
        root.after(5, tick)
        root.mainloop()
