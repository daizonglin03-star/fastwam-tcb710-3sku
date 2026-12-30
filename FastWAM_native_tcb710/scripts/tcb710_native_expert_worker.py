#!/usr/bin/env python3
"""Offline expert with a smaller existing move_to_pose reference-step cap.

No learned policy runs here. The simulator source, validation, physics,
collision checks, action recorder and original grasp policy remain unchanged.
The original executor already supports max_reference_step_override; this
wrapper consistently supplies a smaller bound to that existing interface.
"""
import argparse
from pathlib import Path
import sys

from tcb710_native_data import SIM, digest

sys.path.insert(0, str(SIM))


def main():
    from autoarm.config import load
    from autoarm.executor import AutoExecutor
    from autoarm import runner

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source-xy', type=float, nargs=2, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--reference-step-cap', type=float, default=.0072)
    args = p.parse_args()
    assert 0 < args.reference_step_cap <= .024
    cfg = load(args.config)
    cfg['simulation'].update(seed=args.seed, gui=False, playback_rate=0.)
    cfg['task']['source_xy_world'] = args.source_xy

    class SmallStepExpert(AutoExecutor):
        def move_to_pose(self, *positions, **options):
            original_cap = options.get('max_reference_step_override')
            options['max_reference_step_override'] = min(args.reference_step_cap,
                original_cap if original_cap is not None else args.reference_step_cap)
            return super().move_to_pose(*positions, **options)

    original_executor = runner.AutoExecutor
    runner.AutoExecutor = SmallStepExpert
    try:
        result = runner.run(cfg, args.output)
    finally:
        runner.AutoExecutor = original_executor
    if args.output.is_file():
        import h5py
        with h5py.File(args.output, 'r+') as h:
            h.attrs['offline_expert_reference_step_cap_m'] = args.reference_step_cap
            h.attrs['offline_expert_wrapper_sha256'] = digest(Path(__file__))
            h.attrs['learned_policy_inference'] = False
    print('[SMALL STEP EXPERT]', result['status'], result['success'], flush=True)
    raise SystemExit(0 if result['success'] else 1)


if __name__ == '__main__':
    main()
