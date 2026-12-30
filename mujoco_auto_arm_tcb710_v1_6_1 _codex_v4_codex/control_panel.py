#!/usr/bin/env python3
"""Optional local Tk command panel for an independent MuJoCo TCB710 session.

It spawns main.py live as a child process, sends a bounded line protocol over
stdin, and shows the simulation's actual stdout. No remote-control socket.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk

from autoarm.commands import parse_live_line

ROOT = Path(__file__).resolve().parent


class LivePanel:
    def __init__(self, root):
        self.root = root
        self.proc = None
        self.log_handle = None
        self.log_read = None
        root.title("TCB710 / MuJoCo | Free Parameter Control")
        root.geometry("790x770")
        frame = ttk.Frame(root, padding=14)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        row = 0
        ttk.Label(frame, text="MuJoCo TCB710 自由控制", font=("Sans", 16, "bold")).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(0, 12))
        self.entries = {}
        fields = (
            ("配置文件", "configs/default.json"),
            ("输出 HDF5", "outputs/live_%s.hdf5" % datetime.now().strftime("%Y%m%d_%H%M%S")),
            ("种子", "20261020"),
            ("绝对 XYZ（米）", "0.12,0.00,1.05"),
            ("相对 XYZ（米）", "0.03,0,0"),
            ("轨迹点（;分隔）", "0.12,0,1.05;0.14,-0.08,1.00"),
            ("运动速度比例", "0.5"),
            ("保持/夹爪控制步数", "20"),
        )
        for label, value in fields:
            row += 1
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=4)
            var = tk.StringVar(value=value)
            self.entries[label] = var
            ttk.Entry(frame, textvariable=var).grid(row=row, column=1, columnspan=2,
                                                   sticky="ew", pady=4)
        row += 1
        ttk.Button(frame, text="使用双相机 HDF5 采集配置（640x480）",
                   command=lambda: self.entries["配置文件"].set("configs/tcb710_realsense_fast.json")
                   ).grid(row=row, column=0, columnspan=3, sticky="w", pady=(4, 6))
        row += 1
        ttk.Button(frame, text="物理 Replay：加载已采集 Episode（暂停 / 单步 / 跳转）",
                   command=self.open_physics_replay).grid(
                       row=row, column=0, columnspan=3, sticky="ew", pady=(2, 6))
        row += 1
        self.want_gui = tk.BooleanVar(value=True)
        toggle = ttk.Frame(frame)
        toggle.grid(row=row, column=0, columnspan=3, sticky="w", pady=8)
        ttk.Checkbutton(toggle, text="MuJoCo 实时窗口", variable=self.want_gui).pack(side="left", padx=(0, 24))
        ttk.Label(toggle, text="双视角 RGB / 末端位置与四元数 / 状态保存到单个 HDF5").pack(side="left")
        row += 1
        bar = ttk.Frame(frame)
        bar.grid(row=row, column=0, columnspan=3, sticky="ew", pady=5)
        self.start_button = ttk.Button(bar, text="① 启动仿真", command=self.start)
        self.start_button.pack(side="left", padx=(0, 8))
        ttk.Button(bar, text="读取状态", command=lambda: self.send("status")).pack(side="left", padx=8)
        ttk.Button(bar, text="中断当前动作", command=lambda: self.send("halt")).pack(side="left", padx=8)
        ttk.Button(bar, text="停止（当前动作结束后）", command=lambda: self.send("quit")).pack(side="left", padx=8)
        row += 1
        group = ttk.LabelFrame(frame, text="② 输入参数后发送动作", padding=8)
        group.grid(row=row, column=0, columnspan=3, sticky="ew", pady=10)
        for col in range(3):
            group.columnconfigure(col, weight=1)
        actions = (
            ("移动至绝对 XYZ", self.move),
            ("相对位置点动", self.delta),
            ("按轨迹点移动", self.path),
            ("打开夹爪", lambda: self.send("open " + self.get("保持/夹爪控制步数"))),
            ("闭合夹爪", lambda: self.send("close " + self.get("保持/夹爪控制步数"))),
            ("原位保持", lambda: self.send("hold " + self.get("保持/夹爪控制步数"))),
            ("设置持续速度", lambda: self.send("speed " + self.get("运动速度比例"))),
            ("查看指令帮助", lambda: self.send("help")),
        )
        for idx, (label, action) in enumerate(actions):
            ttk.Button(group, text=label, command=action).grid(row=idx // 3, column=idx % 3,
                                                              sticky="ew", padx=4, pady=4)
        row += 1
        ttk.Label(frame, text="③ 实际仿真日志（控制参数为末端世界坐标，单位米）").grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(5, 4))
        row += 1
        logframe = ttk.Frame(frame)
        logframe.grid(row=row, column=0, columnspan=3, sticky="nsew")
        frame.rowconfigure(row, weight=1)
        self.log = tk.Text(logframe, height=16, wrap="word")
        scroll = ttk.Scrollbar(logframe, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.append("本项目只控制 MuJoCo 仿真机械臂；不会发送任何真机指令。\n")
        self.append("坐标必须可达。程序未提供复杂障碍物碰撞规划或精确速度上限。\n")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.poll()

    def get(self, field):
        return self.entries[field].get().strip()

    def append(self, value):
        self.log.insert("end", value)
        self.log.see("end")

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            messagebox.showwarning("正在运行", "请先结束当前 MuJoCo 会话")
            return
        config = (ROOT / self.get("配置文件")).resolve()
        from autoarm.hdf5_episode import output_path
        output = output_path(ROOT / self.get("输出 HDF5"))
        if not config.is_file():
            messagebox.showerror("配置不存在", str(config))
            return
        if output.exists():
            messagebox.showerror("输出已存在", "请更改 HDF5 文件名，避免覆盖：\n" + str(output))
            return
        cmd = [sys.executable, str(ROOT / "main.py"), "live", "--config", str(config),
               "--seed", self.get("种子"), "--speed", self.get("运动速度比例"),
               "--max-wall-seconds", "3600", "--max-control-steps", "20000",
               "--gui" if self.want_gui.get() else "--headless", "--output", str(output)]
        check = subprocess.run(cmd[:2] + ["plan", "--config", str(config), "--seed", self.get("种子"),
                   "--speed", self.get("运动速度比例")], cwd=str(ROOT), capture_output=True, text=True)
        if check.returncode:
            messagebox.showerror("参数校验失败", (check.stdout + check.stderr)[-1500:])
            return
        try:
            path = ROOT / "live_panel.log"
            self.log_handle = path.open("w", encoding="utf-8")
            self.proc = subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.PIPE,
                stdout=self.log_handle, stderr=subprocess.STDOUT, text=True, bufsize=1)
            self.log_read = path.open("r", encoding="utf-8", errors="replace")
            self.start_button.configure(state="disabled")
            self.append("\n[START] PID %d; output=%s\n" % (self.proc.pid, output))
        except (OSError, ValueError) as exc:
            messagebox.showerror("启动失败", str(exc))

    def open_physics_replay(self):
        from replay_panel import ReplayPanel
        ReplayPanel(self.root)

    def send(self, command):
        if self.proc is None or self.proc.poll() is not None or self.proc.stdin is None:
            messagebox.showwarning("仿真未运行", "请先启动仿真")
            return
        try:
            parse_live_line(command)
            self.proc.stdin.write(command + "\n")
            self.proc.stdin.flush()
            self.append("\n> %s\n" % command)
        except (ValueError, OSError, BrokenPipeError) as exc:
            messagebox.showerror("命令失败", str(exc))

    def move(self):
        self.send("move %s %s" % (self.get("绝对 XYZ（米）"), self.get("运动速度比例")))

    def delta(self):
        self.send("delta %s %s" % (self.get("相对 XYZ（米）"), self.get("运动速度比例")))

    def path(self):
        self.send("path %s %s" % (self.get("轨迹点（;分隔）").replace(" ", ""), self.get("运动速度比例")))

    def poll(self):
        if self.log_read is not None:
            chunk = self.log_read.read()
            if chunk:
                self.append(chunk)
        if self.proc is not None and self.proc.poll() is not None:
            self.append("\n[EXIT] 仿真进程结束，退出码=%d\n" % self.proc.returncode)
            self.proc = None
            self.start_button.configure(state="normal")
            if self.log_read:
                self.log_read.close()
                self.log_read = None
            if self.log_handle:
                self.log_handle.close()
                self.log_handle = None
        self.root.after(300, self.poll)

    def on_close(self):
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno("结束面板", "仿真仍在运行。发送停止指令并关闭面板？"):
                return
            try:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
            except (OSError, BrokenPipeError, AttributeError):
                pass
        self.root.destroy()


def main():
    root = tk.Tk()
    LivePanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
