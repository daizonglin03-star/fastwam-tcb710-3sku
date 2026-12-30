#!/usr/bin/env python3
"""Generate prompt-labelled collection/evaluation plans, without recording data.

Single-target branches share an initial layout to measure instruction following.
Different layout groups permute SKU identities and jitter each position. Sequence
layouts are applied once per session; later targets use the continuing scene.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / 'configs/experiments/tcb710_three_sku_source_v4.json'


def layout_metrics(positions, scene):
    """Conservative XY checks for upright boxes and a downward open gripper.

    The gripper envelope is a collection constraint, never a policy input.
    Historical specs without an envelope/source marker retain their contract.
    """
    sizes = scene['object_sizes_xyz_m']
    yaw = scene['initial_yaw_rad']
    if not math.isfinite(yaw):
        raise ValueError('Initial yaw must be finite')
    half = {sku: [(abs(math.cos(yaw))*size[0]+abs(math.sin(yaw))*size[1])/2,
                  (abs(math.sin(yaw))*size[0]+abs(math.cos(yaw))*size[1])/2]
            for sku, size in sizes.items()}
    if set(positions) != set(sizes) or any(
            len(xy) != 2 or not all(math.isfinite(x) for x in xy)
            for xy in positions.values()):
        raise ValueError('Expected finite XY positions for every SKU')
    gaps = []
    gripper_gaps = []
    envelope = scene.get('open_gripper_xy_half_extent_m')
    edge_margins = []
    bounds = scene.get('source_marker_bounds_xy_m')
    for sku, xy in positions.items():
        if bounds:
            edge_margins.extend(min(xy[axis]-half[sku][axis]-bounds[axis][0],
                                    bounds[axis][1]-xy[axis]-half[sku][axis])
                                for axis in (0, 1))
        for other, other_xy in positions.items():
            if sku == other:
                continue
            gaps.append(math.hypot(*[max(0., abs(xy[axis]-other_xy[axis])
                                        - half[sku][axis]-half[other][axis])
                                    for axis in (0, 1)]))
            if envelope:
                # Conservatively include both the target and all gripper links.
                gripper_gaps.append(math.hypot(*[
                    max(0., abs(xy[axis]-other_xy[axis])
                        - max(envelope[axis], half[sku][axis])-half[other][axis])
                    for axis in (0, 1)]))
    return dict(minimum_footprint_clearance_m=min(gaps),
                minimum_source_edge_margin_m=min(edge_margins) if edge_margins else None,
                minimum_gripper_to_other_footprint_clearance_m=min(gripper_gaps) if gripper_gaps else None)


def validate_layout(positions, scene, require_slots=True):
    metrics = layout_metrics(positions, scene)
    limits = {'minimum_footprint_clearance_m': scene['minimum_object_footprint_clearance_m'],
              'minimum_source_edge_margin_m': scene.get('source_edge_margin_m', 0.),
              'minimum_gripper_to_other_footprint_clearance_m': scene.get('minimum_gripper_to_other_clearance_m', 0.)}
    for key, limit in limits.items():
        if metrics[key] is not None and metrics[key] < limit - 1e-8:
            raise ValueError(f'{key}={metrics[key]:.6f} < {limit:.6f}')
    if require_slots:
        jitter = scene['initial_xy_jitter_half_range_m']
        assigned = []
        for xy in positions.values():
            valid = [i for i, slot in enumerate(scene['initial_source_slots_xy_m'])
                     if all(abs(xy[a]-slot[a]) <= jitter+1e-6 for a in (0, 1))]
            if len(valid) != 1:
                raise ValueError('Each object must occupy one declared source slot')
            assigned.extend(valid)
        if len(set(assigned)) != len(positions):
            raise ValueError('Source slots must be occupied exactly once')
    return metrics


def footprint_clearance(positions, sizes):
    """Minimum Euclidean gap between upright box footprints in world XY."""
    gaps = []
    for a, b in itertools.combinations(positions, 2):
        gap_xy = [max(0., abs(positions[a][axis] - positions[b][axis])
                      - (sizes[a][axis] + sizes[b][axis]) / 2.) for axis in (0, 1)]
        gaps.append(math.hypot(*gap_xy))
    return min(gaps)


def build_plan(spec, mode, split):
    skus = spec['skus']
    scene = spec['scene_design']
    slots = scene['initial_source_slots_xy_m']
    slot_ids = scene['source_slot_ids']
    dataset = spec['single_dataset' if mode == 'single' else 'sequence_dataset'][split]
    count = dataset['layout_groups' if mode == 'single' else 'sessions']
    rng = random.Random(dataset['seed'])
    if len(skus) != 3 or len(slots) != 3 or len(slot_ids) != 3:
        raise ValueError('Expected three SKUs and three source slots')
    if set(spec['instruction_by_sku']) != set(skus):
        raise ValueError('Each SKU must have exactly one registered instruction')
    jitter = scene['initial_xy_jitter_half_range_m']
    if not math.isfinite(jitter) or jitter < 0:
        raise ValueError('XY jitter must be finite and nonnegative')
    sizes = scene['object_sizes_xyz_m']
    assignments = list(itertools.permutations(skus))
    orders = list(itertools.permutations(skus))
    rng.shuffle(assignments)
    rng.shuffle(orders)
    groups, records = [], []
    for index in range(count):
        # Sequence blocks cover every order/slot-assignment combination in
        # their first 36 sessions, without binding an order to one layout.
        assignment_index = (index if mode == 'single' else index // 6 + index % 6) % 6
        assignment = assignments[assignment_index]
        positions = None
        for _ in range(100):
            proposed = {
                sku: [round(slots[slot][axis] + rng.uniform(-jitter, jitter), 6)
                      for axis in (0, 1)]
                for slot, sku in enumerate(assignment)
            }
            try:
                metrics = validate_layout(proposed, scene)
            except ValueError:
                continue
            else:
                positions = proposed
                break
        if positions is None:
            raise ValueError('Cannot sample separated source footprints; revise spacing/jitter')
        group_id = f'{scene["layout_version"]}_{mode}_{split}_{index:04d}'
        layout = dict(layout_group_id=group_id, split=split, layout_version=scene['layout_version'],
                      slot_by_sku={sku: slot_ids[slot] for slot, sku in enumerate(assignment)},
                      initial_positions_xy_m=positions,
                      initial_yaw_rad=scene['initial_yaw_rad'],
                      **{k: round(v, 6) if v is not None else None for k, v in metrics.items()})
        layout['layout_fingerprint'] = hashlib.sha256(json.dumps(
            dict(positions=positions, yaw=scene['initial_yaw_rad'], version=scene['layout_version']),
            sort_keys=True).encode()).hexdigest()
        groups.append(layout)

        def task(sku):
            instruction = spec['instruction_by_sku'][sku]
            return dict(target_sku=sku, instruction=instruction,
                        prompt=spec['text_template'].format(instruction=instruction),
                        placement_goal=scene['placement_goal'],
                        fixed_placement_region_by_sku=False)

        if mode == 'single':
            for sku in skus:
                records.append(dict(episode_id=f'{group_id}_{sku}',
                                    layout_group_id=group_id, split=split,
                                    initial_layout_applied_before_recording=True, **task(sku)))
        else:
            order = orders[index % len(orders)]
            records.append(dict(session_id=group_id, layout_group_id=group_id, split=split,
                                initial_layout_applied_once=True, reset_between_subtasks=False,
                                reposition_between_subtasks=False,
                                segments=[dict(segment_id=n + 1, completed_skus=list(order[:n]),
                                               **task(sku)) for n, sku in enumerate(order)]))
    return dict(artifact_kind='collection_or_evaluation_plan_not_recorded_robot_data',
                layout_version=scene['layout_version'], mode=mode, split=split,
                seed=dataset['seed'], layouts=groups, records=records,
                layout_group_count=len(groups), record_count=len(records),
                task_count=sum(len(r['segments']) if mode == 'sequence' else 1 for r in records),
                prompt_contains_target_coordinates=False,
                placement_goal=scene['placement_goal'],
                single_target_collection_entrypoint='scripts/tcb710_collect_skus.py',
                requires_multi_target_collector_not_yet_implemented=(mode == 'sequence'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, default=DEFAULT_SPEC)
    parser.add_argument('--mode', choices=('single', 'sequence'), required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'development', 'formal'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    raw = args.spec.read_bytes()
    plan = build_plan(json.loads(raw), args.mode, args.split)
    plan.update(spec_path=str(args.spec.resolve()), spec_sha256=hashlib.sha256(raw).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        stream.write(json.dumps(plan, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(output=str(args.out), mode=args.mode, split=args.split,
                          layout_groups=plan['layout_group_count'], records=plan['record_count'],
                          tasks=plan['task_count']), ensure_ascii=False))


if __name__ == '__main__':
    main()
