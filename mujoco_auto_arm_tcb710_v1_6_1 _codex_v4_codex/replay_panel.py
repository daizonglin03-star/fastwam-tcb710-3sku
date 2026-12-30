#!/usr/bin/env python3
"""Tk controller for live MuJoCo physics Replay (not an MP4 player)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent


class ReplayPanel:
    def __init__(self, parent=None):
        self.root = tk.Toplevel(parent) if parent is not None else tk.Tk()
        self.root.title('Panda / MuJoCo | Episode Physics Replay')
        self.root.geometry('760x665')
        self.proc = None
        self.log_read = None
        self.log_write = None
        latest = sorted((ROOT/'outputs').glob('*.hdf5'))
        self.episode = tk.StringVar(value=str(latest[-1]) if latest else 'outputs/episode_001.hdf5')
        self.mode = tk.StringVar(value='state')
        self.speed = tk.StringVar(value='1.0')
        self.seek_step = tk.StringVar(value='0')
        self.using_gui = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value='请选择一条已采集的 Episode')
        frame = ttk.Frame(self.root, padding=12)
        frame.pack(fill='both', expand=True)
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text='完整 Episode / MuJoCo 物理回放',
                  font=('Sans', 15, 'bold')).grid(row=0, column=0, columnspan=4, sticky='w', pady=(0, 10))
        ttk.Label(frame, text='HDF5 数据').grid(row=1, column=0, sticky='w')
        ttk.Entry(frame, textvariable=self.episode).grid(row=1, column=1, columnspan=2,
                                                         sticky='ew', padx=(8, 6))
        ttk.Button(frame, text='浏览', command=self.browse).grid(row=1, column=3)
        ttk.Button(frame, text='检查数据', command=self.inspect).grid(row=2, column=0,
                                                              sticky='w', pady=8)
        ttk.Label(frame, textvariable=self.status, wraplength=580).grid(row=2, column=1,
                                                     columnspan=3, sticky='w')
        modes = ttk.LabelFrame(frame, text='回放方式', padding=9)
        modes.grid(row=3, column=0, columnspan=4, sticky='ew', pady=6)
        ttk.Radiobutton(modes, text='状态 Replay（精准轨迹、可倒退/跳转）',
                        variable=self.mode, value='state').pack(anchor='w')
        self.action_mode_button = ttk.Radiobutton(modes, text='Action Replay（历史数据含控制输入时可用）',
                                                  variable=self.mode, value='actions')
        self.action_mode_button.pack(anchor='w')
        row = ttk.Frame(frame)
        row.grid(row=4, column=0, columnspan=4, sticky='ew', pady=5)
        ttk.Checkbutton(row, text='显示 MuJoCo 3D 窗口', variable=self.using_gui).pack(side='left')
        ttk.Label(row, text='初始速度').pack(side='left', padx=(18, 5))
        ttk.Entry(row, textvariable=self.speed, width=7).pack(side='left')
        self.start_button = ttk.Button(frame, text='启动物理回放（初始暂停）', command=self.start)
        self.start_button.grid(row=5, column=0, columnspan=2, sticky='ew', padx=(0, 4), pady=6)
        ttk.Button(frame, text='退出回放', command=lambda: self.send('quit')).grid(
            row=5, column=2, columnspan=2, sticky='ew', padx=(4, 0), pady=6)
        controls = ttk.Frame(frame)
        controls.grid(row=6, column=0, columnspan=4, sticky='ew', pady=4)
        for label, action in (
                ('▶ 继续', 'resume'), ('Ⅱ 暂停', 'pause'), ('← 上一帧', 'prev'),
                ('下一帧 →', 'next'), ('查看状态', 'status')):
            ttk.Button(controls, text=label, command=lambda v=action: self.send(v)).pack(
                side='left', padx=(0, 6))
        seekbar = ttk.Frame(frame)
        seekbar.grid(row=7, column=0, columnspan=4, sticky='ew', pady=5)
        ttk.Label(seekbar, text='跳转控制步').pack(side='left')
        ttk.Entry(seekbar, textvariable=self.seek_step, width=10).pack(side='left', padx=8)
        ttk.Button(seekbar, text='跳转', command=self.seek).pack(side='left')
        ttk.Label(seekbar, text='上一帧/跳转适用于状态 Replay；Action 模式不能倒退',
                  foreground='#666').pack(side='left', padx=(14, 0))
        ttk.Label(frame, text='运行日志（回放时仅操作 MuJoCo，原 Episode 文件不会修改）').grid(
            row=8, column=0, columnspan=4, sticky='w', pady=(10, 5))
        log_area = ttk.Frame(frame)
        log_area.grid(row=9, column=0, columnspan=4, sticky='nsew')
        frame.rowconfigure(9, weight=1)
        self.log = tk.Text(log_area, wrap='word', height=14)
        self.log.pack(side='left', fill='both', expand=True)
        scroll = ttk.Scrollbar(log_area, command=self.log.yview)
        scroll.pack(side='right', fill='y')
        self.log.configure(yscrollcommand=scroll.set)
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)
        self.root.after(300, self.poll)

    def browse(self):
        path = filedialog.askopenfilename(title='选择 HDF5 数据', initialdir=str(ROOT/'outputs'),
                                         filetypes=[('HDF5', '*.hdf5 *.h5')])
        if path:
            self.episode.set(path)
            self.inspect()

    def episode_path(self):
        path = Path(self.episode.get()).expanduser()
        return (path if path.is_absolute() else ROOT / path).resolve()

    def inspect(self):
        path = self.episode_path()
        try:
            if path.is_file():
                from autoarm.replay import EpisodeReplayData
                meta = EpisodeReplayData(path).manifest
            else:
                meta = json.loads((path/'capture_manifest.json').read_text(encoding='utf-8'))
            frames = int(meta['frames'])
            supports_state = 'physics_replay' in meta
            self.supports_actions = bool(meta.get('action_recorded', True))
            self.action_mode_button.configure(state='normal' if self.supports_actions else 'disabled')
            self.status.set('%d 帧 | 状态快照 %s | %s' %
                            (frames, '齐全' if supports_state else '缺失（旧版）', path))
            if not self.supports_actions:
                self.mode.set('state')
            elif not supports_state:
                self.mode.set('actions')
            return supports_state
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            self.status.set('数据检查失败：%s' % exc)
            return None

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            messagebox.showwarning('回放已启动', '请先退出当前回放进程')
            return
        supports_state = self.inspect()
        if supports_state is None:
            messagebox.showerror('数据不可用', self.status.get())
            return
        if self.mode.get() == 'state' and not supports_state:
            messagebox.showerror('缺少快照', '此数据未保存物理状态，无法进行状态回放。采集时请启用 save_physics_states。')
            return
        if self.mode.get() == 'actions' and not self.supports_actions:
            messagebox.showerror('缺少控制输入', '此数据保留末端位置与四元数，请使用状态 Replay。')
            return
        try:
            speed = float(self.speed.get())
            if not 0.05 <= speed <= 10 or speed != speed:
                raise ValueError('必须是 0.05～10')
        except ValueError:
            messagebox.showerror('速度有误', '回放倍率必须为0.05～10')
            return
        cmd = [sys.executable, str(ROOT/'main.py'), 'replay', '--episode', str(self.episode_path()),
               '--mode', self.mode.get(), '--playback-rate', str(speed),
               '--pause-at-start', '--hold-at-end', '--gui' if self.using_gui.get() else '--headless']
        try:
            self.log_write = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='autoarm_replay_', suffix='.log')
            self.proc = subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.PIPE,
                                         stdout=self.log_write, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1)
            self.log_read = open(self.log_write.name, 'r', encoding='utf-8', errors='replace')
            self.start_button.configure(state='disabled')
            self.append('[REPLAY START] PID=%d | %s\n' % (self.proc.pid, self.mode.get()))
        except (OSError, ValueError) as exc:
            messagebox.showerror('无法启动回放', str(exc))
            self._close_logs()

    def append(self, line):
        self.log.insert('end', line)
        self.log.see('end')

    def send(self, line):
        if self.proc is None or self.proc.poll() is not None or self.proc.stdin is None:
            messagebox.showwarning('回放未运行', '请先启动 Episode Replay')
            return
        try:
            self.proc.stdin.write(line + '\n')
            self.proc.stdin.flush()
            self.append('> %s\n' % line)
        except (OSError, BrokenPipeError) as exc:
            messagebox.showerror('发送失败', str(exc))

    def seek(self):
        try:
            index = int(self.seek_step.get().strip())
            if index < 0:
                raise ValueError()
        except ValueError:
            messagebox.showerror('非法控制步', '请输入非负整数')
            return
        self.send('seek %d' % index)

    def _close_logs(self):
        if self.log_read:
            self.log_read.close()
            self.log_read = None
        if self.log_write:
            self.log_write.close()
            self.log_write = None

    def poll(self):
        if self.log_read:
            new = self.log_read.read()
            if new:
                self.append(new)
        if self.proc is not None and self.proc.poll() is not None:
            self.append('[REPLAY EXIT] code=%s\n' % self.proc.returncode)
            self.proc = None
            self.start_button.configure(state='normal')
            self._close_logs()
        if self.root.winfo_exists():
            self.root.after(300, self.poll)

    def on_close(self):
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno('关闭回放面板', 'MuJoCo Replay 正在运行，结束并关闭吗？'):
                return
            try:
                self.proc.stdin.write('quit\n')
                self.proc.stdin.flush()
            except (OSError, AttributeError):
                pass
        self.root.destroy()


def main():
    app = ReplayPanel()
    app.root.mainloop()


if __name__ == '__main__':
    main()
