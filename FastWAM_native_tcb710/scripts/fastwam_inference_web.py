#!/usr/bin/env python3
"""Launch a local, registry-driven FastWAM inference and video review page."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
from functools import lru_cache
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'configs/tcb710_inference_models.json'
PAGE = ROOT / 'scripts/web/tcb710_inference.html'
PLAYER = ROOT / 'scripts/web/fastwam_inference_player.js'
SERVICE = 'fastwam-tcb710-inference-v1'
REVISION = 'resident-timed-playback-v2'
SKUS = ('all', 'wtnmc_box', 'wznnhz_box', 'ylcnn_box')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def now():
    return datetime.now().astimezone().isoformat()


def local_path(value):
    return (ROOT / value).resolve()


def registry(catalog):
    data = read(catalog)
    ids = set()
    for row in data['models']:
        for key in ('id', 'label', 'checkpoint', 'sha256', 'prepared', 'data', 'method', 'notes'):
            if not row.get(key):
                raise ValueError(f'权重登记缺少字段：{key}')
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', row['id']) or row['id'] in ids:
            raise ValueError('权重 ID 无效或重复。')
        if not re.fullmatch(r'[a-f0-9]{64}', row['sha256']):
            raise ValueError('权重 SHA256 无效。')
        row['score'] = None
        if row.get('evaluation'):
            summary = read(local_path(row['evaluation']))
            count = summary.get('trials_planned', 18)
            if summary.get('trials') != count or len(summary.get('results', [])) != count:
                raise ValueError(f'{row["id"]} 的评测尚未完整，请将 evaluation 设为 null。')
            row['score'] = {k: summary[k] for k in ('successes', 'trials', 'collisions', 'wrong_pickups')}
        ids.add(row['id'])
    if data['default_model'] not in ids:
        raise ValueError('默认权重未登记。')
    runtime = local_path(data['runtime_dir'])
    if not runtime.is_relative_to(ROOT / 'runs'):
        raise ValueError('推理输出目录必须位于项目 runs 内。')
    return data


def get_model(data, model_id):
    return next(row for row in data['models'] if row['id'] == model_id)


def availability(row):
    missing = [p for p in (row['checkpoint'], row['prepared'] + '/dataset_stats.json',
                           row['prepared'] + '/data_manifest.json') if not local_path(p).is_file()]
    return dict(available=not missing, unavailable_reason='文件缺失：' + ', '.join(missing) if missing else '')


def process_identity(pid):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    fields = raw[raw.rfind(')') + 2:].split()
    return dict(pid=pid, state=fields[0], start_ticks=int(fields[19]))


def active(state):
    identity = process_identity(state.get('pid', 0))
    return bool(identity and identity['state'] != 'Z' and
                identity['start_ticks'] == state.get('start_ticks') and
                state.get('phase') in ('starting', 'loading', 'running', 'stopping'))


@contextmanager
def lock(kind):
    identity = hashlib.sha256(str(ROOT).encode()).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / f'fastwam-{os.getuid()}-{identity}-{kind}.lock'
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('另一个推理任务或网页服务正在运行，请等待完成。') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def requests_for(data, layout, sku):
    if sku not in SKUS:
        raise ValueError('SKU 无效。')
    selections = read(local_path(data['requests']))['layouts']
    selected = next(row for row in selections if row['id'] == layout)
    return [r for r in selected['requests'] if sku == 'all' or r['target_sku'] == sku]


def create_job(data, model, layout, sku, publish=True):
    requests = requests_for(data, layout, sku)
    if not availability(model)['available']:
        raise ValueError(availability(model)['unavailable_reason'])
    runtime = local_path(data['runtime_dir'])
    job = runtime / 'sessions' / f'{datetime.now():%Y%m%d_%H%M%S_%f}_{model["id"]}'
    job.mkdir(parents=True)
    save(job / 'plan.json', dict(
        created_at=now(), model=model, layout=layout, requests=requests,
        pause_record=str(local_path(data['pause_record'])), optimizer_updates=0,
        scope='Independent interactive demo on a selected historical training layout; not acceptance.',
        inference=dict(denoise_steps=20, chunk_steps=16, max_steps=800,
                       prediction_samples=1, precision='bf16', integration='fp32',
                       fresh_seeded_noise_each_replan=True, original_physics_and_scoring=True),
        runtime_sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (Path(__file__), ROOT / 'scripts/fastwam_web_runtime.py', PAGE, PLAYER)}))
    save(job / 'state.json', dict(phase='starting', message='正在启动推理…', model_id=model['id'],
         model_label=model['label'], layout=layout, completed=[], created_at=now(), job=job.name))
    if publish:
        save(runtime / 'current.json', dict(job=job.name))
    return job


def encode(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f'.{target.stem}.{os.getpid()}.{threading.get_ident()}.mp4')
    try:
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(source),
                        '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '19',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', str(temp)],
                       check=True, timeout=180)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def run_job(job, session=None, resident_update=None):
    from fastwam_web_runtime import ModelSession, check_gpu, make_video, paused_processes, rollout_with_stop
    from contextlib import nullcontext
    owned = session is None
    session = session or ModelSession()
    plan = read(job / 'plan.json')
    state = read(job / 'state.json')
    state.update(process_identity(os.getpid()), updated_at=now())
    save(job / 'state.json', state)
    try:
        with lock('gpu') if owned else nullcontext():
            save(job.parent.parent / 'current.json', dict(job=job.name))
            allowed = check_gpu(Path(plan['pause_record']))
            import torch
            import tcb710_sku_online as online
            from tcb710_sku_acceptance import source_hashes, verify_records
            scientific_sources = source_hashes()
            if getattr(session, 'scientific_sources', scientific_sources) != scientific_sources:
                raise RuntimeError('科学源码已修改，请释放模型后重新执行，以加载新源码。')
            session.scientific_sources = scientific_sources
            state.update(phase='loading', message='正在准备所选权重；相同权重将复用已加载模型。')
            save(job / 'state.json', state)
            if resident_update:
                resident_update('loading', plan['model'], job.name)
            model, stats, audit = session.acquire(plan['model'], ROOT)
            save(job / 'placement_audit.json', audit)
            if resident_update:
                resident_update('running', plan['model'], job.name)
            print(f'[MODEL] pid={os.getpid()} generation={audit["load_generation"]} '
                  f'reused={audit["model_reused"]} acquire_s={audit["model_acquire_wall_s"]:.3f}', flush=True)
            online.make_video = make_video
            results = []
            state['cases'] = []
            for i, request in enumerate(plan['requests']):
                if (job / 'STOP').exists():
                    break
                case = job / f'case_{i:02d}_{request["target_sku"]}'
                state['cases'].append(dict(case=case.name, instruction=request['instruction'],
                                           target_sku=request['target_sku'], frame=-1, complete=False))
                state.update(phase='running', message='正在根据指令闭环执行。',
                             live_case=case.name, instruction=request['instruction'], frame=0)
                save(job / 'state.json', state)
                result = rollout_with_stop(online, model, stats, case, request, job / 'STOP')
                state['cases'][-1].update(frame=result['executed_steps'], complete=True)
                if (job / 'STOP').exists():
                    break
                if result['policy_instruction'] != request['instruction']:
                    raise ValueError('模型实际指令与网页请求不一致。')
                records = verify_records(dict(results=[result]))
                save(case / 'records_audit.json', dict(passed=True, records=records))
                playback = job / f'live_{i:02d}.mp4'
                encode(result['video'], playback)
                results.append(result)
                state['completed'].append(dict(
                    target_sku=request['target_sku'], status=result['status'],
                    success=result['grasp_and_place_verified'], collision=result['collision'],
                    wrong_pickup=result['wrong_pickup'],
                    video=f'/media/session/{quote(job.name)}/{playback.name}'))
                save(job / 'state.json', state)
            if (job / 'STOP').exists():
                state.update(phase='stopped', message='本次推理已停止，模型保留，可继续执行其他指令。', updated_at=now())
                save(job / 'state.json', state)
                return
            if source_hashes() != scientific_sources:
                raise ValueError('推理过程中科学源码发生变化。')
            if paused_processes(Path(plan['pause_record'])) != allowed:
                raise ValueError('推理过程中训练暂停状态发生变化。')
            summary = dict(
                model_id=plan['model']['id'], model_label=plan['model']['label'],
                checkpoint=plan['model']['checkpoint'], checkpoint_sha256=audit['checkpoint_sha256'],
                layout=plan['layout'], trials=len(results), results=results,
                successes=sum(r['grasp_and_place_verified'] for r in results),
                collisions=sum(r['collision'] for r in results),
                wrong_pickups=sum(r['wrong_pickup'] for r in results),
                scope=plan['scope'], optimizer_updates=0, scientific_sources=scientific_sources,
                records_audits_passed=True, peak_GPU_GiB=torch.cuda.max_memory_allocated() / 2**30,
                completed_at=now(), paused_training_preserved=True, model_runtime=audit)
            save(job / 'summary.json', summary)
            state.update(phase='complete', updated_at=now(),
                         message=f'本次演示：{summary["successes"]}/{summary["trials"]} 成功，'
                                 f'{summary["collisions"]} 次碰撞，{summary["wrong_pickups"]} 次错抓。')
            save(job / 'state.json', state)
    except BaseException as exc:
        state.update(phase='error', message=f'推理未完成：{type(exc).__name__}: {exc}', updated_at=now())
        save(job / 'state.json', state)
        raise
    finally:
        if owned:
            session.release()


def resident_worker(runtime):
    """Read serialized jobs from the HTTP service; retain one model until release."""
    from fastwam_web_runtime import ModelSession
    session = ModelSession()
    current_model = None

    def update(phase, model=None, job=None):
        nonlocal current_model
        if model is not None:
            current_model = model
        save(runtime / 'model_runtime.json', dict(
            **process_identity(os.getpid()), phase=phase, updated_at=now(), job=job,
            model_id=current_model['id'] if current_model else None,
            model_label=current_model['label'] if current_model else None,
            loaded=session.model is not None, load_generation=session.generation))

    try:
        with lock('gpu'):
            update('starting')
            for line in sys.stdin:
                command = json.loads(line)
                if command['op'] == 'release':
                    break
                job = Path(command['job']).resolve()
                if job.parent != runtime / 'sessions':
                    raise ValueError('任务不属于当前网页。')
                with (job / 'run.log').open('a', buffering=1) as log:
                    # Redirect native-library and child-process output as well.
                    old_out, old_err = os.dup(1), os.dup(2)
                    try:
                        sys.stdout.flush()
                        sys.stderr.flush()
                        os.dup2(log.fileno(), 1)
                        os.dup2(log.fileno(), 2)
                        try:
                            run_job(job, session, update)
                        except Exception:
                            traceback.print_exc()
                            session.release()
                    finally:
                        sys.stdout.flush()
                        sys.stderr.flush()
                        os.dup2(old_out, 1)
                        os.dup2(old_err, 2)
                        os.close(old_out)
                        os.close(old_err)
                update('ready' if session.model is not None else 'idle')
    finally:
        session.release()
        update('released')


def latest_frame(case):
    path = case / 'actions.jsonl'
    if path.is_file():
        with path.open('rb') as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 32768))
            for line in reversed(f.read().splitlines()):
                try:
                    return json.loads(line)['frame']
                except (ValueError, KeyError):
                    continue
    return -1


@lru_cache(maxsize=128)
def frame_pair(case, frame):
    import cv2
    import numpy as np
    images = [cv2.imdecode(np.frombuffer((case / 'frames' / f'frame_{frame:05d}_{camera}.png').read_bytes(),
                                        dtype=np.uint8), cv2.IMREAD_COLOR)
              for camera in ('external_full', 'wrist')]
    if any(im is None or im.shape != (224, 224, 3) for im in images):
        raise ValueError('相机帧尚未就绪。')
    ok, jpg = cv2.imencode('.jpg', np.concatenate(images, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError('相机画面编码失败。')
    return jpg.tobytes()


class Application:
    def __init__(self, catalog):
        self.catalog = catalog.resolve()
        data = registry(catalog)
        self.runtime = local_path(data['runtime_dir'])
        (self.runtime / 'sessions').mkdir(parents=True, exist_ok=True)
        self.mutex = threading.Lock()
        self.video_mutex = threading.Lock()
        self.child = None
        self.pending_job = None
        self.releasing = False

    def model_state(self):
        path = self.runtime / 'model_runtime.json'
        state = read(path) if path.is_file() else {}
        identity = process_identity(state.get('pid', 0))
        alive = bool(identity and identity['state'] != 'Z' and
                     identity['start_ticks'] == state.get('start_ticks'))
        if not alive:
            return dict(phase='released', loaded=False, message='模型尚未加载，显存已释放。')
        state['message'] = ('正在释放模型与显存…' if self.releasing else
                            f'正在准备：{state.get("model_label") or "所选权重"}…' if state['phase'] == 'loading' else
                            f'已加载：{state.get("model_label")}；连续执行会复用模型。' if state.get('loaded') else
                            '模型进程已就绪，可执行指令或释放显存。')
        return state

    def state(self):
        pointer = self.runtime / 'current.json'
        if not pointer.is_file():
            return dict(phase='idle', message='选择权重、布局和指令后开始推理。', completed=[],
                        busy=False, model_runtime=self.model_state())
        job = self.job(read(pointer)['job'])
        state = read(job / 'state.json')
        if state.get('pid') and state['phase'] in ('starting', 'loading', 'running', 'stopping') and not active(state):
            state.update(phase='error', message='推理进程已退出，现有记录已保留；可以重新执行。')
        if state.get('live_case'):
            state['frame'] = latest_frame(job / state['live_case'])
            for case in state.get('cases', []):
                if case['case'] == state['live_case']:
                    case['frame'] = state['frame']
        # Older recorded jobs did not carry the full list of playback cases.
        if not state.get('cases') and state.get('live_case'):
            state['cases'] = [dict(case=state['live_case'], instruction=state.get('instruction', ''),
                                   frame=state.get('frame', -1),
                                   complete=state['phase'] in ('complete', 'stopped', 'error'))]
        state['busy'] = active(state) or bool(
            state['phase'] == 'starting' and self.pending_job == state['job'] and
            self.child is not None and self.child.poll() is None)
        state['model_runtime'] = self.model_state()
        return state

    def job(self, name):
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
            raise ValueError('任务 ID 无效。')
        return self.runtime / 'sessions' / name

    def start(self, model_id, layout, sku):
        from fastwam_web_runtime import check_gpu
        with self.mutex:
            if self.state().get('busy'):
                raise RuntimeError('推理正在执行，请等待完成或停止本次推理。')
            if self.releasing and self.child is not None and self.child.poll() is None:
                raise RuntimeError('正在释放模型，请稍后重新执行。')
            data = registry(self.catalog)
            model = get_model(data, model_id)
            requests_for(data, layout, sku)
            if not availability(model)['available']:
                raise ValueError(availability(model)['unavailable_reason'])
            if self.child is None or self.child.poll() is not None:
                with lock('gpu'):
                    check_gpu(local_path(data['pause_record']))
                self.releasing = False
                with (self.runtime / 'resident.log').open('a') as log:
                    self.child = subprocess.Popen(
                        [sys.executable, '-u', str(Path(__file__)), 'resident', '--runtime', str(self.runtime)],
                        cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT / 'src'),
                                          OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'),
                        stdin=subprocess.PIPE, text=True, bufsize=1,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                threading.Thread(target=self.watch, args=(self.child,), daemon=True).start()
            job = create_job(data, model, layout, sku)
            self.pending_job = job.name
            state = read(job / 'state.json')
            state.update(process_identity(self.child.pid))
            save(job / 'state.json', state)
            (job / 'run.log').touch()
            try:
                self.child.stdin.write(json.dumps(dict(op='run', job=str(job))) + '\n')
                self.child.stdin.flush()
            except BrokenPipeError:
                state.update(phase='error', message='模型进程已退出，请重新执行。')
                save(job / 'state.json', state)
                raise RuntimeError(state['message']) from None
            return dict(started=True, pid=self.child.pid, job=job.name, model_id=model_id)

    def watch(self, child):
        code = child.wait()
        with self.mutex:
            if self.child is not child:
                return
            self.releasing = False
            if self.pending_job:
                job = self.job(self.pending_job)
                state = read(job / 'state.json')
                if state['phase'] not in ('complete', 'error', 'stopped'):
                    state.update(phase='error', message=f'推理进程退出（{code}），请查看运行日志。', updated_at=now())
                    save(job / 'state.json', state)

    def stop(self):
        with self.mutex:
            state = self.state()
            if not state.get('busy'):
                return dict(stopped=False)
            job = self.job(state['job'])
            (job / 'STOP').touch()
            if state['phase'] in ('starting', 'loading'):
                os.killpg(state['pid'], signal.SIGTERM)
                state.update(phase='stopped', message='模型加载已停止，显存正在释放。', updated_at=now())
            else:
                state.update(phase='stopping', message='正在停止本次推理并保存记录，模型将保留。', updated_at=now())
            save(job / 'state.json', state)
            return dict(stopped=True)

    def release(self, force=False):
        with self.mutex:
            if self.state().get('busy') and not force:
                raise RuntimeError('请先停止本次推理，再释放模型。')
            if self.child is None or self.child.poll() is not None:
                return dict(released=True)
            self.releasing = True
            if force:
                os.killpg(self.child.pid, signal.SIGTERM)
            else:
                try:
                    self.child.stdin.write(json.dumps(dict(op='release')) + '\n')
                    self.child.stdin.flush()
                except BrokenPipeError:
                    pass
            return dict(releasing=True)

    def history(self, model_id):
        model = get_model(registry(self.catalog), model_id)
        if not model.get('evaluation'):
            return dict(cases=[], message='该权重尚无完整历史评测。')
        summary = read(local_path(model['evaluation']))
        cases = [dict(case=i, target_sku=r['target_sku'], success=r['grasp_and_place_verified'],
                      status=r['status'], collision=r['collision'], wrong_pickup=r['wrong_pickup'],
                      layout=i // 3 + 1, simulated_seconds=r['executed_steps'] / 20,
                      video=f'/media/evaluation/{quote(model_id)}/{i}.mp4')
                 for i, r in enumerate(summary['results'])]
        return dict(cases=cases, **{k: summary[k] for k in ('trials', 'successes', 'collisions', 'wrong_pickups')})

    def historical_video(self, model_id, index):
        model = get_model(registry(self.catalog), model_id)
        if model.get('playback_index'):
            row = read(local_path(model['playback_index']))['cases'][index]
            return local_path(model['playback_index']).parent / row['video']
        summary = read(local_path(model['evaluation']))
        source = Path(summary['results'][index]['video'])
        signature = hashlib.sha256(str(source).encode()).hexdigest()[:16]
        target = self.runtime / 'video_cache' / f'{model_id}_{index}_{signature}.mp4'
        with self.video_mutex:
            if not target.is_file():
                encode(source, target)
        return target

    def sessions(self, model_id):
        data = registry(self.catalog)
        model = get_model(data, model_id)
        rows = []
        for path in sorted((self.runtime / 'sessions').glob('*/summary.json'), reverse=True):
            summary = read(path)
            if summary['model_id'] != model_id:
                continue
            state = read(path.parent / 'state.json')
            rows.append(dict(id=path.parent.name, created_at=summary['completed_at'],
                             successes=summary['successes'], trials=summary['trials'],
                             layout=summary['layout'], videos=state['completed']))
            if len(rows) == 20:
                break
        for i, imported in enumerate(model.get('imported_demos', [])):
            summary = read(local_path(imported['summary']))
            rows.append(dict(id=f'imported_{i}', created_at=imported['label'],
                             successes=summary['successes'], trials=summary['trials'], layout='layout1',
                             videos=[dict(target_sku=r['target_sku'], success=r['grasp_and_place_verified'],
                                          status=r['status'], collision=r['collision'], wrong_pickup=r['wrong_pickup'],
                                          video=f'/media/imported/{model_id}/{i}/{j}.mp4')
                                     for j, r in enumerate(summary['results'])]))
        return dict(sessions=rows)


def serve(catalog, port):
    app = Application(catalog)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, value, status=200):
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def file(self, path):
            # Limited to explicitly resolved page/media paths; no directory server.
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            if self.headers.get('Range'):
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers['Range'])
                if not match or not any(match.groups()):
                    return self.send_error(416)
                a, b = match.groups()
                if a:
                    start = int(a)
                    end = min(int(b), end) if b else end
                else:
                    start = max(0, size - int(b))
                if start > end or start >= size:
                    return self.send_error(416)
                status = 206
            self.send_response(status)
            self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(end - start + 1))
            if status == 206:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            if path.suffix in ('.png', '.html', '.js'):
                self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            with path.open('rb') as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = f.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_GET(self):
            try:
                parsed = urlparse(self.path)
                args = {k: v[0] for k, v in parse_qs(parsed.query).items()}
                path = parsed.path
                if path == '/':
                    return self.file(PAGE)
                if path == '/fastwam_inference_player.js':
                    return self.file(PLAYER)
                if path == '/api/health':
                    return self.reply(dict(service=SERVICE, revision=REVISION, root=str(ROOT),
                                           catalog=str(app.catalog), pid=os.getpid()))
                if path == '/api/models':
                    data = registry(app.catalog)
                    layouts = read(local_path(data['requests']))['layouts']
                    models = [dict(row, **availability(row)) for row in data['models']]
                    return self.reply(dict(models=models, default_model=data['default_model'],
                                           layouts=[dict(id=x['id'], label=x['label']) for x in layouts]))
                if path == '/api/state':
                    return self.reply(app.state())
                if path == '/api/history':
                    return self.reply(app.history(args['model']))
                if path == '/api/sessions':
                    return self.reply(app.sessions(args['model']))
                if path == '/api/log':
                    state = app.state()
                    if not state.get('job'):
                        return self.reply(dict(text=''))
                    log = app.job(state['job']) / 'run.log'
                    with log.open('rb') as f:
                        f.seek(max(0, os.fstat(f.fileno()).st_size - 20000))
                        return self.reply(dict(text=f.read().decode(errors='replace')))
                if path == '/api/frame':
                    state = app.state()
                    camera, frame = args['camera'], int(args['frame'])
                    if camera not in ('external_full', 'wrist') or frame < 0:
                        raise ValueError('相机或帧号无效。')
                    job, case = args.get('job', state['job']), args.get('case', state['live_case'])
                    if not re.fullmatch(r'case_\d{2}_(wtnmc_box|wznnhz_box|ylcnn_box)', case):
                        raise ValueError('场景 ID 无效。')
                    return self.file(app.job(job) / case / 'frames' /
                                     f'frame_{frame:05d}_{camera}.png')
                if path == '/api/frame-pair':
                    case, frame = args['case'], int(args['frame'])
                    if not re.fullmatch(r'case_\d{2}_(wtnmc_box|wznnhz_box|ylcnn_box)', case) or not 0 <= frame <= 800:
                        raise ValueError('场景或帧号无效。')
                    folder = app.job(args['job']) / case
                    if frame > latest_frame(folder):
                        return self.reply(dict(error='画面正在缓冲。'), 409)
                    body = frame_pair(folder, frame)
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(body)))
                    self.send_header('Cache-Control', 'private, max-age=3600, immutable')
                    self.end_headers()
                    self.wfile.write(body)
                    return
                parts = path.strip('/').split('/')
                if len(parts) == 4 and parts[:2] == ['media', 'evaluation']:
                    index = int(parts[3].removesuffix('.mp4'))
                    if index < 0:
                        raise ValueError('Invalid case')
                    return self.file(app.historical_video(parts[2], index))
                if len(parts) == 4 and parts[:2] == ['media', 'session']:
                    if not re.fullmatch(r'live_\d{2}\.mp4', parts[3]):
                        raise ValueError('Invalid video')
                    return self.file(app.job(parts[2]) / parts[3])
                if len(parts) == 5 and parts[:2] == ['media', 'imported']:
                    model = get_model(registry(app.catalog), parts[2])
                    i, j = int(parts[3]), int(parts[4].removesuffix('.mp4'))
                    if min(i, j) < 0:
                        raise ValueError('Invalid video')
                    folder = local_path(model['imported_demos'][i]['summary']).parent
                    return self.file(folder / f'live_{j:02d}.mp4')
                self.send_error(404)
            except (KeyError, ValueError, IndexError, StopIteration, FileNotFoundError) as exc:
                self.reply(dict(error=str(exc) or '记录不存在。'), 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                traceback.print_exc()
                self.reply(dict(error=str(exc)), 500)

        def do_POST(self):
            try:
                if self.headers.get_content_type() != 'application/json':
                    return self.reply(dict(error='请求必须使用 application/json。'), 400)
                origin = self.headers.get('Origin')
                if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}',
                                             f'http://localhost:{self.server.server_port}'):
                    return self.reply(dict(error='请求来源无效。'), 403)
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 32768:
                    raise ValueError('请求长度无效。')
                body = json.loads(self.rfile.read(length))
                if self.path == '/api/run':
                    return self.reply(app.start(body['model'], body['layout'], body['sku']))
                if self.path == '/api/stop':
                    return self.reply(app.stop())
                if self.path == '/api/release':
                    return self.reply(app.release())
                self.send_error(404)
            except (ValueError, KeyError, StopIteration) as exc:
                self.reply(dict(error=str(exc) or '权重或布局不存在。'), 400)
            except RuntimeError as exc:
                self.reply(dict(error=str(exc)), 409)
            except Exception as exc:
                traceback.print_exc()
                self.reply(dict(error=str(exc)), 500)

    with lock('web'):
        server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
        info = dict(pid=os.getpid(), port=server.server_port,
                    url=f'http://127.0.0.1:{server.server_port}/', catalog=str(app.catalog), started_at=now())
        save(app.runtime / 'server.json', info)
        print(info['url'], flush=True)
        previous_term = signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        try:
            server.serve_forever()
        finally:
            app.release(force=True)
            server.server_close()
            signal.signal(signal.SIGTERM, previous_term)


def launch(args):
    data = registry(args.catalog)
    runtime = local_path(data['runtime_dir'])
    runtime.mkdir(parents=True, exist_ok=True)
    url = f'http://127.0.0.1:{args.port}/'
    expected = dict(service=SERVICE, root=str(ROOT), catalog=str(args.catalog.resolve()))

    def existing():
        try:
            with urlopen(url + 'api/health', timeout=1) as response:
                health = json.load(response)
        except Exception:
            with socket.socket() as connection:
                connection.settimeout(1)
                if connection.connect_ex(('127.0.0.1', args.port)) == 0:
                    raise RuntimeError(f'端口 {args.port} 已被其他服务占用，请使用 --port 指定其他端口。') from None
            return False
        if any(health.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f'端口 {args.port} 已被其他服务占用，请使用 --port 指定其他端口。')
        return True

    if not existing():
        for executable in ('ffmpeg', 'ffprobe', 'nvidia-smi'):
            if not shutil.which(executable):
                raise RuntimeError(f'缺少命令：{executable}')
        log_path = runtime / 'server.log'
        with log_path.open('a') as log:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__)), 'serve',
                                      '--catalog', str(args.catalog.resolve()), '--port', str(args.port)],
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(80):
            if existing():
                break
            if child.poll() is not None:
                raise RuntimeError(f'网页服务启动失败，查看：{log_path}')
            time.sleep(.25)
        else:
            raise RuntimeError(f'网页服务尚未就绪，查看：{log_path}')
    print(f'FastWAM 推理网页：{url}\n权重目录：{args.catalog.resolve()}\n推理记录：{runtime}')
    if not args.no_open:
        try:
            webbrowser.open(url, new=2)
        except Exception:
            print('请在这台 Ubuntu 的浏览器中打开上述地址。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('launch', 'serve', 'check', 'run'):
        sub = modes.add_parser(mode)
        sub.add_argument('--catalog', type=Path, default=CATALOG)
        if mode in ('launch', 'serve'):
            sub.add_argument('--port', type=int, default=8876)
        if mode == 'launch':
            sub.add_argument('--no-open', action='store_true')
        if mode == 'run':
            sub.add_argument('--model', required=True)
            sub.add_argument('--layout', default='layout1')
            sub.add_argument('--sku', choices=SKUS, default='all')
    worker = modes.add_parser('worker')
    worker.add_argument('--job', type=Path, required=True)
    resident = modes.add_parser('resident')
    resident.add_argument('--runtime', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'launch':
        launch(args)
    elif args.mode == 'serve':
        serve(args.catalog, args.port)
    elif args.mode == 'worker':
        run_job(args.job.resolve())
    elif args.mode == 'resident':
        resident_worker(args.runtime.resolve())
    elif args.mode == 'check':
        data = registry(args.catalog)
        print(json.dumps([dict(id=x['id'], **availability(x)) for x in data['models']], ensure_ascii=False, indent=2))
    else:
        data = registry(args.catalog)
        run_job(create_job(data, get_model(data, args.model), args.layout, args.sku, publish=False))


if __name__ == '__main__':
    main()
