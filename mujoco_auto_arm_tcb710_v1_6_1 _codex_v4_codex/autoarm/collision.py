"""Classify real MuJoCo contacts for the arm motion stop policy."""
from .gripper_4c2 import FINGER_CONTACT_NAMES


class CollisionBlocked(RuntimeError):
    def __init__(self, contacts):
        self.contacts = contacts
        pairs = ', '.join('%s / %s' % tuple(c['geoms']) for c in contacts)
        super().__init__('Motion stopped after unexpected collision: ' + pairs)


def unexpected_contacts(mj, model, data, robot_geom_ids, can_geom_id):
    """Allow finger/object grasp contacts; stop other robot/environment contact.

    This reads the contact solver, not a rendered image or an object-height
    heuristic. No poses, velocities, contact forces, or collision masks change.
    """
    import numpy as np
    found = []
    for index, contact in enumerate(data.contact):
        a, b = int(contact.geom1), int(contact.geom2)
        if not ({a, b} & robot_geom_ids):
            continue
        names = (model.geom(a).name, model.geom(b).name)
        if can_geom_id in (a, b) and any(n in FINGER_CONTACT_NAMES for n in names):
            continue
        force = np.zeros(6)
        mj.mj_contactForce(model, data, index, force)
        normal = max(0.0, float(force[0]))
        # Ignore unforced, just-touching broad-phase contacts.
        if not (float(contact.dist) < -0.0003 or
                (float(contact.dist) <= 0.0 and normal > 0.2)):
            continue
        found.append({'geoms': list(names),
                      'penetration_mm': max(0.0, -1000.0*float(contact.dist)),
                      'normal_force_n': normal})
    return found
