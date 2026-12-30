TCB710 + 4C2 GRASP failure diagnosis, for v1.6.1 + v1.6.2 patch

1) From the project root, extract this archive (it adds a single new script):
   unzip ~/Downloads/TCB710_4C2_Grasp_Failure_Diagnostic.zip

2) Run against the FAILED Episode that already exists:
   python scripts/diagnose_grasp_episode.py \
     outputs/tcb710_pickplace_test001 \
     --out outputs/tcb710_grasp_diagnosis_test001

3) Share terminal output and outputs/tcb710_grasp_diagnosis_test001/grasp_diagnosis.json.

The script reconstructs the full TCB710+4C2 geometry from saved MuJoCo state
at every 20Hz observation and computes the can tilt/displacement timeline,
left/right contact proxy distances and first contact/first tip steps.
It does NOT modify your robot model or Episode, does NOT need a GUI,
and does NOT change any prior successful controller/replay function.

The report represents restored 20Hz checkpoints, not an exact substep contact
force measurement. Do not claim the original contact impulse was measured.
