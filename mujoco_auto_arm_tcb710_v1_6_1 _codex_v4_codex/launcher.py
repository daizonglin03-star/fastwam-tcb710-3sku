#!/usr/bin/env python3
"""Optional Tkinter desktop launcher for independent MuJoCo tasks."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parent


class Launcher:
    def __init__(self, root):
        self.root = root
        root.title("MuJoCo TCB710 - Standalone Task Launcher")
        root.geometry("650x525")
        self.fields = {}
        defaults = (
            ("Task", "pick_place_can"),
            ("Seed", "20261020"),
            ("Source XY (optional)", ""),
            ("Target XY (optional)", ""),
            ("Target offset XY", "0,0"),
            ("EEF target XYZ", "0.0,-0.25,1.08"),
            ("Waypoints XYZ (; separated)", "0.0,-0.25,1.05;0.10,-0.20,1.13"),
            ("IK speed (0.1..1)", "0.75"),
            ("Playback speed (1=realtime)", "1.0"),
            ("Output HDF5", "outputs/gui_task_001.hdf5"),
        )
        frame = ttk.Frame(root, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Independent TCB710 / MuJoCo", font=("Sans", 15, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
        for i, (label, value) in enumerate(defaults, start=1):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", padx=(0, 15), pady=5)
            var = tk.StringVar(value=value)
            self.fields[label] = var
            if label == "Task":
                box = ttk.Combobox(frame, textvariable=var, state="readonly",
                                   values=("pick_place_can", "move_to_pose", "waypoints"))
            else:
                box = ttk.Entry(frame, textvariable=var)
            box.grid(row=i, column=1, sticky="ew", pady=4)
        frame.columnconfigure(1, weight=1)
        self.gui = tk.BooleanVar(value=True)
        checks = ttk.Frame(frame)
        checks.grid(row=11, column=0, columnspan=2, sticky="w", pady=8)
        ttk.Checkbutton(checks, text="Live MuJoCo window", variable=self.gui).pack(side="left", padx=(0, 24))
        ttk.Label(checks, text="Save two cameras + XYZ/quaternion state to one HDF5").pack(side="left")
        actions = ttk.Frame(frame)
        actions.grid(row=12, column=0, columnspan=2, sticky="ew", pady=8)
        ttk.Button(actions, text="Start robot", command=self.launch).pack(side="left")
        ttk.Button(actions, text="Validate", command=self.validate).pack(side="left", padx=12)
        ttk.Label(frame, text="Each start must use a NEW output path; old runs are never overwritten.",
                  foreground="#666").grid(row=13, column=0, columnspan=2, sticky="w", pady=4)

    def command(self, command="run"):
        get = lambda x: self.fields[x].get().strip()
        task = get("Task")
        argv = [sys.executable, str(ROOT / "main.py"), command, "--config",
                str(ROOT / "configs" / "default.json"), "--task", task,
                "--seed", get("Seed"), "--speed", get("IK speed (0.1..1)"),
                "--playback-rate", get("Playback speed (1=realtime)")]
        if self.gui.get():
            argv.append("--gui")
        else:
            argv.append("--headless")
        if task == "pick_place_can":
            if get("Source XY (optional)"):
                argv += ["--source-xy", get("Source XY (optional)")]
            if get("Target XY (optional)"):
                argv += ["--target-xy", get("Target XY (optional)")]
            elif get("Target offset XY"):
                argv += ["--target-offset", get("Target offset XY")]
        if task == "move_to_pose":
            argv += ["--eef-target", get("EEF target XYZ")]
        if task == "waypoints":
            argv += ["--waypoints", get("Waypoints XYZ (; separated)")]
        if command == "run":
            from autoarm.hdf5_episode import output_path
            argv += ["--output", str(output_path(ROOT / get("Output HDF5")))]
        return argv

    def validate(self):
        cmd = self.command("plan")
        result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if result.returncode:
            messagebox.showerror("Invalid settings", (result.stdout + result.stderr)[-2000:])
        else:
            messagebox.showinfo("Configuration", "Configuration valid. Start robot to open MuJoCo.")

    def launch(self):
        check = subprocess.run(self.command("plan"), cwd=str(ROOT),
                               capture_output=True, text=True)
        if check.returncode:
            messagebox.showerror("Invalid settings", (check.stdout + check.stderr)[-2000:])
            return
        cmd = self.command("run")
        output = Path(cmd[cmd.index("--output")+1])
        if output.exists():
            messagebox.showerror("Output already exists", "%s\nChange HDF5 filename to a new name." % output)
            return
        try:
            proc = subprocess.Popen(cmd, cwd=str(ROOT),
                                    stdout=(ROOT / "last_launcher.log").open("w"),
                                    stderr=subprocess.STDOUT)
        except OSError as exc:
            messagebox.showerror("Launch failed", str(exc))
            return
        messagebox.showinfo("MuJoCo started", "Process PID: %d\nCheck last_launcher.log for progress.\nRun output: %s" % (proc.pid, output))


if __name__ == "__main__":
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print("Desktop GUI unavailable: %s. Use python main.py run --gui instead." % exc)
        raise SystemExit(2)
    Launcher(root)
    root.mainloop()
