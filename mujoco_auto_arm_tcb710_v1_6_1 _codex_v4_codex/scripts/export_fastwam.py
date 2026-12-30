#!/usr/bin/env python3
"""Fast-WAM LeRobot v3 conversion from TCB710 HDF5 v3 episodes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoarm.fastwam_adapter import audit_hdf5, export_lerobot_v3, list_hdf5_sources
from autoarm.fastwam_action_contract import (TARGET_ACTION_SPACE, LEGACY_ACTION_SPACE,
                                             EEF_OFFSET_ACTION_SPACE,
                                             EEF_STATE_SPACE,JOINT_STATE_SPACE)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("inspect", help="Audit HDF5 v3 before export")
    scan.add_argument("--input", required=True)
    scan.add_argument("--reject-static", action="store_true")
    exp = sub.add_parser("export", help="Convert to LeRobot v3 via official writer")
    exp.add_argument("--input", required=True)
    exp.add_argument("--output", required=True)
    exp.add_argument("--include-failures", action="store_true",
                     help="Only for data-interface testing; do not treat failed episodes as expert success")
    exp.add_argument("--reject-static", action="store_true")
    exp.add_argument("--image-size", type=int, default=224)
    exp.add_argument("--repo-id", default="local/tcb710_fastwam")
    exp.add_argument("--action-space", choices=(TARGET_ACTION_SPACE, LEGACY_ACTION_SPACE,EEF_OFFSET_ACTION_SPACE),
                     default=TARGET_ACTION_SPACE)
    exp.add_argument('--state-space',choices=(EEF_STATE_SPACE,JOINT_STATE_SPACE),default=EEF_STATE_SPACE)
    args = p.parse_args()
    try:
        sources = list_hdf5_sources(args.input)
        if args.command == "inspect":
            from dataclasses import asdict
            res = []
            for f in sources:
                try:
                    res.append({"audit": asdict(audit_hdf5(f, reject_static=args.reject_static))})
                except (OSError, ValueError) as exc:
                    res.append({"source": str(f), "error": str(exc)})
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 1 if not res or any("error" in item for item in res) else 0
        report = export_lerobot_v3(
            sources, args.output, include_failures=args.include_failures,
            image_size=args.image_size, repo_id=args.repo_id, reject_static=args.reject_static,
            action_space=args.action_space,
            state_space=args.state_space,
        )
        print(json.dumps({key: value for key, value in report.items() if key != "episodes"},
                         ensure_ascii=False, indent=2))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Fast-WAM export failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
