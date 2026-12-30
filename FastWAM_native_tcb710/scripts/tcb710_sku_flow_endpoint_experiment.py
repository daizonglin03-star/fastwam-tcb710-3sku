#!/usr/bin/env python3
"""Register and audit a matched ordinary-state pure-noise objective experiment."""
import argparse
from collections import Counter
from pathlib import Path
import shlex
import shutil

import numpy as np

from tcb710_native_data import ROOT, digest, read, write
from tcb710_sku_campaign import OUT, timestamp


ARMS = ('flow52_baseline', 'flow52_endpoint')


def prepare(out):
    assert read(out/'local52_focused/summary.json')['completed']
    candidates = []
    for arm, step in [('capacity48_m1', 1600), ('local52_focused', 1200)]:
        bench = out/arm/f'online_{step:06d}/benchmark_summary.json'
        score = read(bench)
        assert score['trials'] == score['trials_planned'] == 18
        evidence = out/f'{arm}_noise_{step:06d}/summary.json'
        assert read(evidence)['completed']
        candidates.append((score['successes'], -score['collisions'],
                           -score['wrong_pickups'], arm, step, bench, evidence))
    selected = max(candidates)
    checkpoint = out/selected[3]/f'step_{selected[4]:06d}.pt'
    source = out/'flow52_source_snapshot'
    source.mkdir(exist_ok=False)
    files = [*sorted((ROOT/'scripts').glob('tcb710_native_*.py')),
             Path(__file__), ROOT/'scripts/tcb710_sku_online.py',
             ROOT/'scripts/tcb710_sku_campaign.py']
    for path in files:
        shutil.copy2(path, source/path.name)
    write(source/'source_hashes.json', {str(p.relative_to(ROOT)): digest(p) for p in files})
    plans = []
    for arm, probability in zip(ARMS, ('0', '.5')):
        command = list(read(out/'local52_focused_command.json')['command'])
        command.remove('--stop-on-development-pass')
        for flag, value in {'--out': out/arm, '--init': checkpoint, '--steps': 800,
                            '--seed': 2026110906}.items():
            command[command.index(flag)+1] = str(value)
        command += ['--unpaired-conditional-endpoint-probability', probability]
        item = dict(command=command, cwd=str(ROOT), created_at=timestamp(),
            maximum_updates=800, evaluation_updates=[400, 800],
            training_only_not_acceptance=True,
            factor='ordinary-state objective: scheduler-weighted flow versus 50-percent pure-noise/unit-weight replacement; paired objectives unchanged',
            expected_endpoint_update_fraction=.35 if probability != '0' else 0.,
            initialization=str(checkpoint), initialization_sha256=digest(checkpoint),
            initialization_selection='most full seen-training successes, then fewest collisions/wrong pickups, between M1 best and completed local52 final',
            score_source_sha256=digest(selected[5]), noise_evidence_sha256=digest(selected[6]),
            model_and_sampling_unchanged=True,
            gate='18/18 seen training, zero collision/wrong pickup; independent-noise repeat, then reused development9, development60, frozen formal300')
        write(out/f'{arm}_command.json', item)
        (out/f'run_{arm}.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd '
            + shlex.quote(str(ROOT)) + '\nexport OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src\nexec '
            + shlex.join(command) + '\n')
        plans.append(item)
    write(out/'flow52_comparison_plan.json', dict(created_at=timestamp(), arms=plans,
        source_hashes_sha256=digest(source/'source_hashes.json'),
        rationale='Separate endpoint supervision from more state coverage and visual-layer changes. A noise reconstruction gap motivates this ablation but does not establish its cause or predict task success.',
        independent_objective_rng=True, samples_and_model_noise_must_match=True,
        new_raw_demonstrations=0, validation_and_normalization_unchanged=True))
    print('Prepared matched flow52 objective comparison from', checkpoint, flush=True)


def audit(out):
    configs = [read(out/a/'run_config.json') for a in ARMS]
    differences = {k: [c.get(k) for c in configs] for k in configs[0].keys() | configs[1].keys()
                   if configs[0].get(k) != configs[1].get(k)}
    assert set(differences) == {'out', 'unpaired_conditional_endpoint_probability', 'objective'}, differences
    assert differences['unpaired_conditional_endpoint_probability'] == [0., .5]
    initial = [read(out/a/'initial_validation.json')['loss'] for a in ARMS]
    assert initial[0] == initial[1]
    logs = [[__import__('json').loads(line) for line in (out/a/'train_steps.jsonl').read_text().splitlines()]
            for a in ARMS]
    assert len(logs[0]) == len(logs[1]) == 800
    for rows in logs:
        assert [r['step'] for r in rows] == list(range(1, 801))
        assert all(np.isfinite([r['loss'], r['grad_norm']]).all() for r in rows)
    assert all(a['sampled_frames'] == b['sampled_frames'] and a['sampling_kind'] == b['sampling_kind']
               for a, b in zip(*logs))
    assert all(a['update_objective'] == b['update_objective']
               for a, b in zip(*logs) if a['sampling_kind'] != 'ordinary')
    result = dict(passed=True, created_at=timestamp(), config_differences=differences,
        identical_initial_validation_loss=initial[0], identical_sampled_episode_frame_pairs=True,
        identical_sampling_kinds=True, paired_objectives_unchanged=True,
        model_noise_seeds_identical='same training seed, step and microbatch; loss consumes the same noise/time random draws',
        updates_per_arm=800,
        objectives={arm: dict(Counter(r['update_objective'] for r in rows)) for arm, rows in zip(ARMS, logs)},
        configurations_sha256=[digest(out/a/'run_config.json') for a in ARMS])
    write(out/'flow52_comparison_audit.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['prepare', 'audit'])
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    (prepare if args.operation == 'prepare' else audit)(args.out.resolve())
