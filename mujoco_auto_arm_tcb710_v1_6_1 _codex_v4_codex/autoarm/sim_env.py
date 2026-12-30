import numpy as np



def make_env(render=False, image_size=384, hard_reset=False, controller="IK_POSE",
             camera_width=None, camera_height=None, robot="TCB710",
             contact_profile="baseline", wrist_camera_profile="legacy",
             gripper_collision_profile="cad_hulls", arm_motion_profile="legacy",
             collision_guard=True, external_camera_profile='legacy', object_scene='products',
             environment_profile='legacy'):
    """Create Panda PickPlaceCan with robosuite's PyBullet IK controller.

    Tested target stack:
      - Python 3.8
      - MuJoCo 2.3.2
      - robosuite b9d8d3de...
      - pybullet-svl >= 3.1.6.4
    """
    camera_width = image_size if camera_width is None else int(camera_width)
    camera_height = image_size if camera_height is None else int(camera_height)
    if robot == "TCB710":
        from .tcb710_env import TCB710Env
        return TCB710Env(render=render, camera_width=camera_width,
                         camera_height=camera_height, controller=controller,
                         contact_profile=contact_profile,
                         wrist_camera_profile=wrist_camera_profile,
                         gripper_collision_profile=gripper_collision_profile,
                         arm_motion_profile=arm_motion_profile, collision_guard=collision_guard,
                         external_camera_profile=external_camera_profile,
                         object_scene=object_scene, environment_profile=environment_profile)
    if environment_profile != 'legacy':
        raise ValueError('Room furnishing requires TCB710')
    if robot != "Panda":
        raise ValueError("Unsupported robot: %r" % robot)
    import robosuite as suite
    from robosuite.controllers import load_controller_config
    controller_config = load_controller_config(default_controller=controller)

    env = suite.make(
        env_name="PickPlaceCan",
        robots="Panda",
        controller_configs=controller_config,
        has_renderer=render,
        has_offscreen_renderer=True,
        render_camera="agentview",
        use_camera_obs=True,
        use_object_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=[camera_height, camera_height],
        camera_widths=[camera_width, camera_width],
        camera_depths=[False, False],
        reward_shaping=False,
        control_freq=20,
        horizon=10000,
        ignore_done=True,
        hard_reset=hard_reset,
    )
    return env


def get_rgb(obs, camera="agentview"):
    key = f"{camera}_image"
    if key not in obs:
        raise KeyError(f"Missing camera key {key}. Available keys: {list(obs.keys())}")
    return np.asarray(obs[key], dtype=np.uint8).copy()


def get_can_object(env):
    return next(obj for obj in env.objects if obj.name == "Can")


def get_can_pos(env):
    return np.asarray(env.sim.data.body_xpos[env.obj_body_id["Can"]], dtype=np.float32).copy()


def get_can_quat(env):
    """Return can quaternion in robosuite xyzw convention.

    MuJoCo body_xquat is wxyz.
    """
    q_wxyz = np.asarray(env.sim.data.body_xquat[env.obj_body_id["Can"]], dtype=np.float32)
    return np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float32)


def get_can_pose(env):
    return get_can_pos(env), get_can_quat(env)


def get_can_half_size(env):
    obj = get_can_object(env)
    return np.asarray(obj.get_bounding_box_half_size(), dtype=np.float32).copy()


def get_bin_target(env):
    idx = env.object_to_id["can"]
    return np.asarray(env.target_bin_placements[idx], dtype=np.float32).copy()


def get_bin_object_goal_pose(env, object_quat=None, clearance=0.004):
    """Desired Can root pose inside its target bin, derived from geometry.

    target_bin_placements provides the target bin center in XY and bin floor Z.
    We place the object center one object half-height above the floor.
    """
    target = get_bin_target(env)
    custom_xy = getattr(env, "autoarm_target_xy", None)
    if custom_xy is not None:
        target[:2] = np.asarray(custom_xy, dtype=np.float32)
    half = get_can_half_size(env)
    pos = target.copy()
    pos[2] = float(env.bin2_pos[2]) + float(half[2]) + float(clearance)
    if object_quat is None:
        object_quat = get_can_quat(env)
    return pos.astype(np.float32), np.asarray(object_quat, dtype=np.float32).copy()


def get_eef_pose(obs):
    return (
        np.asarray(obs["robot0_eef_pos"], dtype=np.float32).copy(),
        np.asarray(obs["robot0_eef_quat"], dtype=np.float32).copy(),
    )


def can_is_grasped(env):
    can_obj = get_can_object(env)
    return bool(
        env._check_grasp(
            gripper=env.robots[0].gripper,
            object_geoms=can_obj.contact_geoms,
        )
    )


def can_above_bin(env):
    """Whether Can center is horizontally inside its target bin quarter."""
    p = get_can_pos(env)
    target = get_bin_target(env)
    custom_xy = getattr(env, "autoarm_target_xy", None)
    if custom_xy is not None:
        target[:2] = np.asarray(custom_xy, dtype=np.float32)
    return bool(
        abs(float(p[0] - target[0])) < float(env.bin_size[0]) / 4.0
        and abs(float(p[1] - target[1])) < float(env.bin_size[1]) / 4.0
    )


def can_near_bin_goal(env, z_tol=0.035):
    goal, _ = get_bin_object_goal_pose(env)
    p = get_can_pos(env)
    return bool(can_above_bin(env) and abs(float(p[2] - goal[2])) < float(z_tol))


def can_in_bin(env):
    return bool(env._check_success())


def get_temp_object_goal_pose(env, current_xy=None, object_quat=None, clearance=0.006):
    """Temporary placement pose in the source / local area.

    The default keeps the current object XY and only lowers it back to the
    source-bin floor. This makes the recovery branch a genuine alternative to
    TRANSFER from the same lifted state: LOWER means "put it down locally".
    """
    half = get_can_half_size(env)
    if current_xy is None:
        current_xy = get_can_pos(env)[:2]
    current_xy = np.asarray(current_xy, dtype=np.float32)

    if hasattr(env, "bin1_pos"):
        floor_z = float(np.asarray(env.bin1_pos)[2])
    else:
        # Conservative fallback for custom envs: infer the support height from
        # the current object center and its half-height.
        floor_z = float(get_can_pos(env)[2] - half[2])

    pos = np.array(
        [float(current_xy[0]), float(current_xy[1]), floor_z + float(half[2]) + float(clearance)],
        dtype=np.float32,
    )
    if object_quat is None:
        object_quat = get_can_quat(env)
    return pos, np.asarray(object_quat, dtype=np.float32).copy()


def get_alt_bin_object_goal_pose(env, object_quat=None, clearance=0.004, shift_fraction=0.12):
    """Alternative valid placement pose used when the nominal bin spot is occupied.

    The point is shifted toward the center of bin2 so it remains inside the
    target-bin region while producing a visibly different TRANSFER future.
    """
    nominal, quat = get_bin_object_goal_pose(
        env,
        object_quat=object_quat,
        clearance=clearance,
    )
    pos = nominal.copy()
    bin_size = np.asarray(env.bin_size, dtype=np.float32)
    bin_center = np.asarray(env.bin2_pos, dtype=np.float32)

    dx = float(bin_center[0] - nominal[0])
    dy = float(bin_center[1] - nominal[1])
    sx = np.sign(dx) if abs(dx) > 1e-8 else 1.0
    sy = np.sign(dy) if abs(dy) > 1e-8 else 0.0

    pos[0] += float(sx * shift_fraction * bin_size[0])
    pos[1] += float(sy * shift_fraction * bin_size[1])
    return pos.astype(np.float32), quat


def can_near_object_goal(env, goal_pos, xy_tol=0.045, z_tol=0.045):
    """Generic object-position success test for temporary / alternate goals."""
    p = get_can_pos(env)
    goal = np.asarray(goal_pos, dtype=np.float32)
    return bool(
        np.linalg.norm(p[:2] - goal[:2]) <= float(xy_tol)
        and abs(float(p[2] - goal[2])) <= float(z_tol)
    )
