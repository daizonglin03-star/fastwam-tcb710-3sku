#!/usr/bin/env python3
"""Compare predefined native action-chunk settings on development positions.

This is model development, never formal acceptance. Every executed action is
the model prediction; there is no filtering, gripping helper or extra network.
"""
import argparse
from pathlib import Path

from tcb710_native_data import read, write, digest, prepared_stats
from tcb710_native_model import load_model, checkpoint_metadata
from tcb710_native_online import benchmark
from tcb710_native_acceptance import DEVELOPMENT, source_hashes


CONFIGURATIONS = {
    'fp32fresh4': dict(chunk_steps=4, denoise_steps=20, resample_noise=True, seed=2026120392, fp32_flow=True),
    'fp32fresh8': dict(chunk_steps=8, denoise_steps=20, resample_noise=True, seed=2026120392, fp32_flow=True),
    'fp32fresh16': dict(chunk_steps=16, denoise_steps=20, resample_noise=True, seed=2026120392, fp32_flow=True),
    'fresh16_50': dict(chunk_steps=16, denoise_steps=50, resample_noise=True, seed=2026120392),
    'fp32fresh16_50': dict(chunk_steps=16, denoise_steps=50, resample_noise=True, seed=2026120392, fp32_flow=True),
    'fp32fixed4': dict(chunk_steps=4, denoise_steps=20, resample_noise=False, seed=0, fp32_flow=True),
    'fp32fixed8': dict(chunk_steps=8, denoise_steps=20, resample_noise=False, seed=0, fp32_flow=True),
    'fp32fixed16': dict(chunk_steps=16, denoise_steps=20, resample_noise=False, seed=0, fp32_flow=True),
    'fresh8': dict(chunk_steps=8, denoise_steps=20, resample_noise=True, seed=2026120392),
    'fresh16': dict(chunk_steps=16, denoise_steps=20, resample_noise=True, seed=2026120392),
    'fresh12': dict(chunk_steps=12, denoise_steps=20, resample_noise=True, seed=2026120392),
    'fresh20': dict(chunk_steps=20, denoise_steps=20, resample_noise=True, seed=2026120392),
    'fresh24': dict(chunk_steps=24, denoise_steps=20, resample_noise=True, seed=2026120392),
    'fresh32': dict(chunk_steps=32, denoise_steps=20, resample_noise=True, seed=2026120392),
    'fixed4': dict(chunk_steps=4, denoise_steps=20, resample_noise=False, seed=0),
    'fixed8': dict(chunk_steps=8, denoise_steps=20, resample_noise=False, seed=0),
    'fixed16': dict(chunk_steps=16, denoise_steps=20, resample_noise=False, seed=0),
    'fresh4_50': dict(chunk_steps=4, denoise_steps=50, resample_noise=True, seed=2026120392),
    'fresh8_50': dict(chunk_steps=8, denoise_steps=50, resample_noise=True, seed=2026120392),
    'fixed8_50': dict(chunk_steps=8, denoise_steps=50, resample_noise=False, seed=0),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--configurations', nargs='+', choices=list(CONFIGURATIONS),
                   default=list(CONFIGURATIONS))
    args = p.parse_args()
    args.checkpoint, args.out = args.checkpoint.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = checkpoint_metadata(args.checkpoint)
    prepared = Path(metadata['prepared'])
    assert digest(prepared / 'dataset_stats.json') == metadata['stats_sha256']
    frozen = source_hashes()
    write(args.out / 'plan.json', dict(kind='development_only_not_formal_acceptance',
          checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint),
          configurations={key: CONFIGURATIONS[key] for key in args.configurations},
          positions=DEVELOPMENT, added_parameters=0, action_postprocessing='gripper clip only',
          source_hashes=frozen))
    model = load_model(args.checkpoint)
    results, candidate = {}, None
    for label in args.configurations:
        result = benchmark(model, prepared_stats(prepared), args.out / label,
                           DEVELOPMENT, stop_on_failure=True, **CONFIGURATIONS[label])
        results[label] = dict(successes=result['successes'], trials=result['trials'],
                              collisions=result['collisions'])
        if result['trials'] == result['successes'] == len(DEVELOPMENT):
            candidate = label
        write(args.out / 'result.json', dict(kind='development_only_not_formal_acceptance',
              candidate=candidate, results=results, formal_acceptance_required=True))
        print('[NATIVE TUNING]', label, results[label], flush=True)
        if candidate:
            break
    assert source_hashes() == frozen


if __name__ == '__main__':
    main()
