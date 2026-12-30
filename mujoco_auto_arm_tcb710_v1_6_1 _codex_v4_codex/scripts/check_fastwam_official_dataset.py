#!/usr/bin/env python3
"""Smoke-test a TCB710 LeRobot v3 export with Fast-WAM's own dataset reader.

Run in the already-working `fastwam` Conda environment, not the LeRobot writer
Conda environment. No model weights, GPU allocation, or LIBERO assets required.
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fastwam-repo", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    repo = Path(args.fastwam_repo).expanduser().resolve()
    dataset = Path(args.dataset).expanduser().resolve()
    sys.path.insert(0, str(repo / "src"))
    from fastwam.datasets.lerobot3.base_lerobot_dataset import BaseLerobotDataset

    ds = BaseLerobotDataset(
        dataset_dirs=[str(dataset)],
        shape_meta={
            "images": [
                {"key": "image", "raw_shape": [3, 224, 224], "shape": [3, 224, 224]},
                {"key": "wrist_image", "raw_shape": [3, 224, 224], "shape": [3, 224, 224]},
            ],
            "action": [{"key": "default", "raw_shape": 7, "shape": 7}],
            "state": [{"key": "default", "raw_shape": 8, "shape": 8}],
        },
        obs_size=33,
        action_size=32,
        val_set_proportion=0.0,
        is_training_set=True,
        image_subsample_stride=4,
        video_backend="pyav",
    )
    sample = ds[args.index]
    action = sample["action"]["default"]
    state = sample["state"]["default"]
    external = sample["images"]["image"]
    wrist = sample["images"]["wrist_image"]
    assert tuple(action.shape) == (32, 7), action.shape
    assert tuple(state.shape) == (33, 8), state.shape
    assert tuple(external.shape) == tuple(wrist.shape) == (9, 3, 224, 224), (external.shape, wrist.shape)
    assert not sample["action_is_pad"].any(), "Selected sample includes padded action steps"
    assert not sample["state_is_pad"].any(), "Selected sample includes padded state steps"
    assert not sample["image_is_pad"].any(), "Selected sample includes padded image steps"
    import torch
    assert torch.isfinite(action).all().item() and torch.isfinite(state).all().item()
    print(json.dumps({
        "official_fastwam_reader": True,
        "dataset_frames": len(ds),
        "sample_index": args.index,
        "action_shape": list(action.shape),
        "state_shape": list(state.shape),
        "external_rgb_shape": list(external.shape),
        "wrist_rgb_shape": list(wrist.shape),
        "prompt_task": sample["task"],
        "padding": False,
        "verified": True,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
