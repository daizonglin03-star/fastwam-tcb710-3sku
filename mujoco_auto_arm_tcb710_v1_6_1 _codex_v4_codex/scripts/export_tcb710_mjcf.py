#!/usr/bin/env python3
"""Export current native TCB710 scene for separate MuJoCo inspection."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from autoarm.tcb710_model import save_scene

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='outputs/tcb710_scene.xml')
    args=parser.parse_args()
    path=save_scene(Path(args.out))
    print('TCB710 MJCF:', path.resolve())
