# Independent simulator architecture

```
launcher.py (optional Tk form) / main.py (command-line parameters)
                        |
                        v
                 autoarm/config.py
                strict parameter schema
                        |
                        v
  autoarm/runner.py ---> autoarm/sim_env.py ---> installed robosuite/MuJoCo
          |                      ^
          v                      |
  autoarm/executor.py ---> autoarm/skills.py ---> autoarm/pose_utils.py
          |
          v
  autoarm/recorder.py ---> outputs/<run>/ MP4, JSON, CSV, HTML
```

The robot controller uses the **installed** legacy `IK_POSE` interface. No
imports, sys.path modifications or configuration references to the user's two
previous projects exist in the running Python code. The desktop launcher spawns
the same independent CLI in a subprocess.

## Interoperability

This standalone v1 is self-contained for scripted physics control, not model
inference. A future optional risk-provider extension could load independently
packaged model weights or use an external network API; that is not a runtime
requirement or a current capability.

## Limits

The tested physical scheme in the source project had oscillating waypoint
motion in some seeds. To preserve the 6-skill semantics, the standalone v1
retains the relative-reference legacy IK controller behavior. `speed_scale`
is user configurable, but no collision/path guarantees are asserted.

The robot and Can meshes come from the external `robosuite` installation.
Truly embedding all physics engine binaries/robot assets is unnecessary for
project independence and may have distribution/licensing constraints.

Current task types: pick_place_can, move_to_pose, waypoints. Configurable
object placement is applied via MuJoCo's own free-joint qpos. The target stays
inside the target bin's valid quarter, respecting geometry and physics.

## v1.1 Free-control extension

```text
    user JSON / terminal command / independent Tk panel
                  |
            config.validate
                  |
            commands.py (bounded action contracts)
                  |
       runner.py -> AutoExecutor -> legacy IK_POSE -> MuJoCo
           |                             |
      events/CSV/video             read actual EEF/world state
```

The graphical control panel starts a separate local simulator subprocess and
sends line-delimited commands via standard input; there is no exposed HTTP
server or remote network action API. A background stdin reader never touches
MuJoCo: all MuJoCo environment stepping and rendering remain on the simulator
main thread. `halt` sets an in-process event, consumed in `AutoExecutor._step()`
before the next simulation step. Every completed, failed, or cancelled command
is logged; model inference and collision-free planning are not in this version.
