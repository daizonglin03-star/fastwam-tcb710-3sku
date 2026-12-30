"""Min-Max storage of controller actions, independent of controller gains."""
import numpy as np


CONTROLLER_ACTION_SPACE = 'normalized_relative_ik_pose'
MINMAX_ACTION_SPACE = 'minmax_relative_ik_pose'
CONTROLLER_ACTION = 'state/controller_action'


def _bounds(minimum, maximum):
    minimum, maximum = (np.asarray(v, dtype=np.float64) for v in (minimum, maximum))
    if (minimum.shape != (7,) or maximum.shape != (7,)
            or not np.isfinite([minimum, maximum]).all() or np.any(maximum <= minimum)):
        raise ValueError('Invalid Min-Max action bounds')
    return minimum, maximum


def normalize_action(command, minimum, maximum):
    """Map effective controller input to [0,1] using shared action_spec bounds."""
    minimum, maximum = _bounds(minimum, maximum)
    command = np.asarray(command, dtype=np.float64)
    return ((np.clip(command, minimum, maximum) - minimum) / (maximum - minimum)).astype(np.float32)


def denormalize_action(action, minimum, maximum):
    """Recover the effective (clipped) controller input from Min-Max storage."""
    minimum, maximum = _bounds(minimum, maximum)
    return (minimum + np.asarray(action, dtype=np.float64) * (maximum - minimum)).astype(np.float32)


def read_controller_actions(episode):
    """Return exact dispatched commands for replay/export, checking new storage."""
    space = episode.attrs.get('action_space', CONTROLLER_ACTION_SPACE)
    action = episode['action']
    if space == CONTROLLER_ACTION_SPACE:
        return action[:]
    if space != MINMAX_ACTION_SPACE:
        raise ValueError('Unknown Action storage space: ' + str(space))
    attrs = action.attrs
    if (attrs.get('normalization') != 'minmax'
            or attrs.get('normalization_source') != 'env.action_spec'
            or not np.array_equal(attrs.get('feature_range'), [0., 1.])
            or not attrs.get('clip_before_normalization', False)):
        raise ValueError('Invalid Min-Max action metadata')
    minimum, maximum = _bounds(attrs.get('minimum'), attrs.get('maximum'))
    if CONTROLLER_ACTION not in episode:
        raise ValueError('Missing dispatched controller Action')
    raw = episode[CONTROLLER_ACTION]
    if (raw.shape != action.shape or raw.dtype != np.float32
            or raw.attrs.get('action_space') != CONTROLLER_ACTION_SPACE
            or raw.attrs.get('alignment') != 'transition'):
        raise ValueError('Invalid dispatched controller Action')
    commands, stored = raw[:], action[:]
    if not np.isfinite(commands).all() or not np.isfinite(stored).all():
        raise ValueError('Nonfinite Min-Max/controller Action')
    if not np.array_equal(stored, normalize_action(commands, minimum, maximum)):
        raise ValueError('Min-Max Action differs from dispatched controller command')
    # Avoid float32 round-trip loss and retain the original pre-clipping input.
    return commands
