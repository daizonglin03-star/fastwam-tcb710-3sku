#!/usr/bin/env python3
"""Serialize finalized expert export, input audit, native training and acceptance.

This is orchestration only. A failed quality check stops the pipeline; expert
success is never reported as learned-policy success.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from tcb710_native_data import ROOT, read, write

PYTHON = '/home/yhn/miniforge3/envs/fastwam/bin/python'
EXPORT_PYTHON = '/home/yhn/miniforge3/envs/fastwam-export/bin/python'
RAW = ROOT / 'runs/native_steady196_raw'
DATA = ROOT / 'runs/native_steady196_lerobot'
PREPARED = ROOT / 'runs/native_steady196_frozen600_prepared'
TRAIN = ROOT / 'runs/native_steady196_r10'
STATUS = ROOT / 'runs/native_training_status.json'
ENV = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), OMP_NUM_THREADS='2',
           MKL_NUM_THREADS='2', MUJOCO_GL='egl',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')


def status(stage, **extra):
    value = read(STATUS)
    value.update(status=stage, pipeline_pid=os.getpid(), **extra)
    temporary = STATUS.with_suffix('.tmp')
    write(temporary, value)
    temporary.replace(STATUS)
    print('[STEADY PIPELINE]', stage, flush=True)


def run(command, log, stage):
    with log.open('w') as output:
        process = subprocess.Popen(command, cwd=ROOT, env=ENV,
                                   stdout=output, stderr=subprocess.STDOUT)
        status(stage, pid=process.pid, command=command, log=str(log))
        code = process.wait()
    if code:
        raise RuntimeError(f'{stage} exited {code}; see {log}')


def main():
    global RAW, DATA, PREPARED, TRAIN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=RAW)
    parser.add_argument('--prefix', default='native_steady196')
    parser.add_argument('--training-run', default='native_steady196_r10')
    parser.add_argument('--init', default='runs/native600_grasp_balanced_r9/step_000500.pt')
    parser.add_argument('--attempts', type=int, default=196)
    parser.add_argument('--min-train', type=int, default=100)
    parser.add_argument('--min-val', type=int, default=25)
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=20261117)
    parser.add_argument('--position-seed', type=int, default=2026111801)
    args = parser.parse_args()
    assert Path(args.prefix).name == args.prefix and Path(args.training_run).name == args.training_run
    RAW = args.batch.resolve()
    DATA = ROOT / f'runs/{args.prefix}_lerobot'
    PREPARED = ROOT / f'runs/{args.prefix}_frozen600_prepared'
    TRAIN = ROOT / f'runs/{args.training_run}'
    status('waiting_for_finalized_steady_expert_collection')
    while True:
        if (RAW / 'batch_totals.json').exists():
            totals = read(RAW / 'batch_totals.json')
            if totals['completed']:
                break
        collection_pid = read(STATUS)['collection_pid']
        if not Path(f'/proc/{collection_pid}').exists():
            raise RuntimeError('Collection stopped before finalization')
        time.sleep(5)
    assert totals['attempts_finished'] == totals['attempts_planned'] == args.attempts
    assert totals['training_episodes'] >= args.min_train and totals['validation_episodes'] >= args.min_val
    assert totals['split_assigned_before_collection']
    for split in ('train', 'val'):
        run([EXPORT_PYTHON, 'scripts/tcb710_native_data_export.py', '--batch', str(RAW),
             '--out', str(DATA / split), '--split', split],
            ROOT / f'runs/{args.prefix}_export_{split}.log', f'exporting_steady_{split}')
    run([PYTHON, 'scripts/tcb710_native_data.py', '--out', str(PREPARED),
         '--train-export', str(DATA / 'train'), '--validation-export', str(DATA / 'val'),
         '--normalization-from', 'runs/native600_prepared', '--historical-normalization'],
        ROOT / f'runs/{args.prefix}_prepare.log', 'preparing_steady_data_with_original_training_scales')
    run([PYTHON, 'scripts/tcb710_native_audit.py', '--prepared', str(PREPARED),
         '--out', str(ROOT / f'runs/{args.prefix}_input_audit')],
        ROOT / f'runs/{args.prefix}_input_audit.log', 'auditing_steady_official_inputs')
    input_audit = read(ROOT / f'runs/{args.prefix}_input_audit/input_audit.json')
    assert input_audit['passed']
    for split in ('train', 'val'):
        for field in ('action', 'state'):
            assert input_audit['normalization_clipping'][split][field]['clipped_values'] == 0
    command = [PYTHON, 'scripts/tcb710_native_train.py', '--prepared', str(PREPARED),
        '--out', str(TRAIN), '--init', args.init,
        '--steps', str(args.steps), '--batch', '2', '--accum', '4', '--lr', str(args.lr),
        '--action-blocks', '16', '--video-kv-blocks', '9', '--video-qo-blocks', '6',
        '--video-patch', '--video-ffn-blocks', '1', '--first-action-weight', '2',
        '--weighted-action-steps', '16', '--low-source-sample-probability', '0.25',
        '--eval-every', '500', '--online-every', '500', '--online-positions', 'grid9',
        '--online-chunk-steps', '16', '--online-fp32-flow', '--seed', str(args.seed),
        '--stop-on-development-pass']
    status('steady_native_training_ready', current_run=str(TRAIN),
        initial_checkpoint=args.init, initial_checkpoint_training_episodes=None,
        initial_checkpoint_training_provenance='see prior checkpoint and development record; not training from scratch',
        current_phase_train_episodes=totals['training_episodes'],
        independent_validation_episodes=totals['validation_episodes'],
        expert_motion=read(RAW / 'batch_plan.json')['expert_settings'],
        normalization_prepared='runs/native600_prepared',
        normalization_scope='previously_trained_600_episodes; current_validation_not_used',
        learning_rate=args.lr, low_source_sample_probability=.25,
        formal_acceptance_passed=False)
    run(command, ROOT / f'runs/{args.training_run}.log', 'training_steady_native_original_layers')
    summary = read(TRAIN / 'summary.json')
    checkpoint = Path(summary['checkpoint'])
    development = read(TRAIN / f"online_{summary['steps']:06d}_summary.json")
    if development['successes'] != 9 or development['trials'] != 9:
        status('steady_training_completed_development_not_passed', checkpoint=str(checkpoint),
               latest_development_successes=development['successes'],
               latest_development_trials=development['trials'])
        return
    acceptance = ROOT / f'runs/{args.training_run}_acceptance'
    run([PYTHON, 'scripts/tcb710_native_acceptance.py', '--checkpoint', str(checkpoint),
         '--out', str(acceptance), '--chunk-steps', '16', '--fp32-flow',
         '--position-seed', str(args.position_seed), '--action-seed', '2026110392'],
        ROOT / f'runs/{args.training_run}_acceptance.log', 'frozen_native_formal_acceptance')
    proof = read(acceptance / 'result.json')
    assert proof['passed'] and proof['successes'] == proof['trials'] == 20
    status('native_formal_acceptance_passed_pending_export_reload',
           checkpoint=str(checkpoint), formal_acceptance_passed=True,
           formal_acceptance=str(acceptance))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('steady_pipeline_stopped_for_review', pipeline_error=f'{type(exc).__name__}: {exc}')
        raise
