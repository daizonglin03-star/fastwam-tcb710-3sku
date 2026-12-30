#!/usr/bin/env python3
"""Generate a non-destructive Fast-WAM IK bridge regression script.

Run from the MuJoCo simulator project root. Does not modify the source script.
"""
from pathlib import Path
import ast

src = Path("scripts/compare_fastwam_ik_control.py")
dst = Path("scripts/regress_fastwam_ik_bridge.py")

if not src.is_file():
    raise SystemExit(f"STOP: source not found: {src}")
if dst.exists():
    raise SystemExit(f"STOP: destination already exists (not overwritten): {dst}")
if not Path("autoarm/fastwam_ik_adapter.py").is_file():
    raise SystemExit("STOP: adapter not found: autoarm/fastwam_ik_adapter.py")

s = src.read_text(encoding="utf-8")


def change(old, new, label):
    global s
    count = s.count(old)
    if count != 1:
        raise RuntimeError(f"STOP: {label}: expected one match, found {count}")
    s = s.replace(old, new, 1)


change(
    "from autoarm.sim_env import make_env, get_can_pos\n",
    "from autoarm.sim_env import make_env, get_can_pos\n"
    "from autoarm.fastwam_ik_adapter import FastWAMIKAdapter, SafetyStop\n",
    "adapter import",
)
change(
    '        replay = ReplaySession(\n'
    '            ep, env, mode="actions", tolerance_m=0.002\n'
    '        )\n',
    '        replay = ReplaySession(\n'
    '            ep, env, mode="actions", tolerance_m=0.002\n'
    '        )\n'
    '        adapter = (\n'
    '            FastWAMIKAdapter(env, mode="expert")\n'
    '            if mode.startswith("faithful_") else None\n'
    '        )\n',
    "ReplaySession initialization",
)
change(
    '                resets += int(ep.controller_reset_counts[i])\n'
    '\n'
    '            else:\n',
    '                resets += int(ep.controller_reset_counts[i])\n'
    '\n'
    '            elif mode in ("faithful_auto", "faithful_recorded"):\n'
    '                # Two explicit hypotheses for reset event semantics.\n'
    '                saved = int(ep.controller_reset_counts[i])\n'
    '                before = saved if mode == "faithful_recorded" else 0\n'
    '                try:\n'
    '                    info, meta = adapter.step(raw, reset_before=before)\n'
    '                except (SafetyStop, RuntimeError, ValueError) as exc:\n'
    '                    reason = f"ADAPTER_ERROR step={i+1}: {exc}"\n'
    '                    break\n'
    '                a = np.asarray(meta["action7"], dtype=float)\n'
    '                reset_seen = int(meta["reset_before"]) + int(meta["reset_during"])\n'
    '                resets += reset_seen\n'
    '                if reset_seen != saved:\n'
    '                    reason = (\n'
    '                        f"RESET_MISMATCH step={i+1} "\n'
    '                        f"saved={saved} seen={reset_seen} "\n'
    '                        f"before={meta[\'reset_before\']} "\n'
    '                        f"during={meta[\'reset_during\']}"\n'
    '                    )\n'
    '                if info.get("collision_guard", {}).get("blocked"):\n'
    '                    reason = reason or f"COLLISION_GUARD action={i}"\n'
    '\n'
    '            else:\n',
    "expert/faithful branch",
)
change(
    '            rows.append(row)\n',
    '            rows.append(row)\n'
    '            if (mode.startswith("faithful_") and reason is None\n'
    '                    and row["eef_vs_expert_m"] > 0.002):\n'
    '                reason = (\n'
    '                    f"TRAJECTORY_MISMATCH step={i+1}, "\n'
    '                    f"error={row[\'eef_vs_expert_m\']:.6f}m"\n'
    '                )\n',
    "per-step regression error check",
)
change(
    '            "applied_resets": resets,\n',
    '            "applied_resets": resets,\n'
    '            "max_eef_vs_expert_m": max(\n'
    '                (r["eef_vs_expert_m"] for r in rows), default=None\n'
    '            ),\n'
    '            "regression_pass": bool(\n'
    '                mode.startswith("faithful_")\n'
    '                and reason is None\n'
    '                and len(rows) == n\n'
    '                and all(not r["clipped"] for r in rows)\n'
    '                and max(\n'
    '                    (r["eef_vs_expert_m"] for r in rows),\n'
    '                    default=float("inf")\n'
    '                ) <= 0.002\n'
    '            ),\n',
    "regression summary",
)
change(
    '    modes = (\n'
    '        "native",\n'
    '        "capped_with_resets",\n'
    '        "capped_no_resets",\n'
    '    )\n',
    '    modes = (\n'
    '        "native",\n'
    '        "faithful_auto",\n'
    '        "faithful_recorded",\n'
    '    )\n',
    "mode selection",
)
change(
    '        (out / "comparison_summary.json").write_text(\n'
    '            json.dumps(report, indent=2)\n'
    '        )\n',
    '        (out / "comparison_summary.json").write_text(\n'
    '            json.dumps(report, indent=2)\n'
    '        )\n'
    '        if mode.startswith("faithful_"):\n'
    '            status = "PASS" if report["branches"][mode]["regression_pass"] else "FAIL"\n'
    '            print(f"[REGRESSION {status}] {mode}: "\n'
    '                  f"{report[\'branches\'][mode][\'stopped\']}", flush=True)\n',
    "progress summary",
)

# Do not create a partial script on syntax failure.
ast.parse(s, filename=str(dst))
dst.write_text(s, encoding="utf-8")
print(f"Created: {dst}")
print("Original source untouched.")
