#!/usr/bin/env python3
"""Generate a Fast-WAM data YAML without modifying Fast-WAM model code."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="Absolute or relative LeRobot v3 export root")
    p.add_argument("--fastwam-repo", required=True, help="Cloned official FastWAM GitHub repository")
    p.add_argument("--config-name", default="tcb710_lerobot_v30")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    template = root / "integration/fastwam/configs/data/tcb710_lerobot_v30.yaml"
    dataset = Path(args.dataset).expanduser().resolve()
    if not (dataset / "meta/info.json").exists():
        raise ValueError(f"Not a finalized LeRobot dataset: {dataset}")
    target = Path(args.fastwam_repo).expanduser().resolve() / "configs/data" / (args.config_name + ".yaml")
    if target.exists():
        raise FileExistsError(f"Will not overwrite an existing FastWAM config: {target}")
    payload = template.read_text(encoding="utf-8").replace("__FASTWAM_DATASET_DIR__", str(dataset))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(payload, encoding="utf-8")
    print(target)
    print("Choose with: data=" + args.config_name)


if __name__ == "__main__":
    main()
