"""Fixed external-camera poses for the TCB710 tabletop work area."""
from __future__ import annotations

import numpy as np

EXTERNAL_CAMERA_PROFILES = ('legacy', 'tabletop_overview')
TABLETOP_POS = (0.90, 0.55, 1.60)
TABLETOP_LOOK_AT = (0.13, 0.0, 0.88)
TABLETOP_FOVY = 48


def external_camera_attrs(profile='legacy'):
    if profile == 'legacy':
        # Preserve historical XML exactly so saved model signatures still match.
        return {'name': 'agentview', 'pos': '1.35 -1.15 1.45',
                'xyaxes': '0.65 0.76 0 -0.35 0.30 0.89', 'fovy': '54'}
    if profile != 'tabletop_overview':
        raise ValueError('Unknown external camera profile: %r' % profile)
    forward = np.asarray(TABLETOP_LOOK_AT) - np.asarray(TABLETOP_POS)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return {'name': 'agentview', 'pos': ' '.join('%0.12g' % v for v in TABLETOP_POS),
            'xyaxes': ' '.join('%0.12g' % v for v in np.concatenate((right, up))),
            'fovy': str(TABLETOP_FOVY)}
