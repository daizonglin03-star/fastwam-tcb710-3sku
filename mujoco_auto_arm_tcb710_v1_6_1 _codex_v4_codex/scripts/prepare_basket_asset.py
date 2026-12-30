#!/usr/bin/env python3
"""Generate the self-contained MuJoCo basket mesh used by the sim."""
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'basket'
VERTICES = []
FACES = []


def box(center, size, angle=0.0):
    cx, cy, cz = center
    sx, sy, sz = (v / 2 for v in size)
    ca, sa = math.cos(angle), math.sin(angle)
    local = [(-sx,-sy,-sz),(sx,-sy,-sz),(sx,sy,-sz),(-sx,sy,-sz),
             (-sx,-sy,sz),(sx,-sy,sz),(sx,sy,sz),(-sx,sy,sz)]
    start = len(VERTICES) + 1
    for x, y, z in local:
        VERTICES.append((cx + ca*x - sa*y, cy + sa*x + ca*y, cz + z))
    for f in ((1,2,3,4),(5,8,7,6),(1,5,6,2),(2,6,7,3),(3,7,8,4),(5,1,4,8)):
        FACES.append(tuple(start + i - 1 for i in f))


def bar(a, b, width=0.020, depth=0.020):
    ax, ay, az = a; bx, by, bz = b
    dx, dy, dz = bx-ax, by-ay, bz-az
    angle = math.atan2(dy, dx)
    length = math.sqrt(dx*dx + dy*dy + dz*dz)
    # The basket bail lies in the XZ plane; this axis-aligned box is sufficient
    # for the upright supports and horizontal top, with diagonal bars omitted.
    if abs(dz) > abs(dx) * 1.5:
        box(((ax+bx)/2, (ay+by)/2, (az+bz)/2), (width, depth, length))
    else:
        box(((ax+bx)/2, (ay+by)/2, (az+bz)/2), (length, depth, width), angle)


# Open slatted base and walls, matching the supplied preview's yellow basket.
box((0, 0, 0.012), (0.29, 0.20, 0.024))
for x in [-.135,-.09,-.045,0,.045,.09,.135]:
    box((x, -.103, .090), (.012, .014, .145))
    box((x,  .103, .090), (.012, .014, .145))
for y in [-.075,-.025,.025,.075]:
    box((-.148, y, .090), (.014, .012, .145))
    box(( .148, y, .090), (.014, .012, .145))
for y in (-.108, .108):
    box((0, y, .168), (.32, .020, .020))
for x in (-.158, .158):
    box((x, 0, .168), (.020, .22, .020))
# Upright bail and its top bar.
bar((-.115, 0, .175), (-.115, 0, .295))
bar(( .115, 0, .175), ( .115, 0, .295))
bar((-.115, 0, .295), ( .115, 0, .295))

lines = ['# Generated from model_basket_22.usd preview; dimensions in meters',
         'o basket_22']
lines.extend('v %.9g %.9g %.9g' % v for v in VERTICES)
lines.extend('f %d %d %d %d' % f for f in FACES)
(ROOT / 'basket_mujoco.obj').write_text('\n'.join(lines) + '\n')
print('Wrote', ROOT / 'basket_mujoco.obj', 'with', len(VERTICES), 'vertices')
