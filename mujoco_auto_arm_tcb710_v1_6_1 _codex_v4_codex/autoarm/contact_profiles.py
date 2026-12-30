"""Controlled, reproducible MuJoCo solver A/B profiles for 4C2 grip drift.

No changes are made to geometry, actuator, controller, friction coefficients
or recorded Action semantics. Profile is saved in Episode configuration.
These are EXPERIMENTAL simulation knobs, not calibrated hardware physics.
"""
from __future__ import annotations
import json
from pathlib import Path

# Deliberate one-factor-at-a-time comparison: baseline -> enhanced friction
# impedance -> NoSlip post-processing. Baseline produces the EXACT v1.6.5 XML.
CONTACT_PROFILES = ('baseline', 'elliptic5', 'elliptic5_noslip2')


def normalize_contact_profile(profile):
    if profile not in CONTACT_PROFILES:
        raise ValueError('Unknown 4C2 contact solver profile %r, choose %s' %
                         (profile, ', '.join(CONTACT_PROFILES)))
    return profile


def solver_options(profile):
    profile = normalize_contact_profile(profile)
    if profile == 'baseline':
        return {}
    attrs = {'cone': 'elliptic', 'impratio': '5'}
    if profile == 'elliptic5_noslip2':
        attrs['noslip_iterations'] = '2'
    return attrs


def profile_from_episode(episode_dir):
    root = Path(episode_dir)
    path = root / 'episode_summary.json'
    if not path.is_file():
        raise FileNotFoundError('Episode summary required to select original contact solver: %s' % path)
    data = json.loads(path.read_text(encoding='utf-8'))
    profile = data.get('config', {}).get('simulation', {}).get('contact_profile', 'baseline')
    return normalize_contact_profile(profile)
