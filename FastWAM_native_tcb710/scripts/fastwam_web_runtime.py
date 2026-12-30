"""Web inference resources: exact checkpoint loading, GPU placement and video IO.

No training code is invoked. Placement follows the completed 2026-11-10 demo;
the original neural operations still run on the GPU, with unchanged BF16 values.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


class ModelSession:
    """Keep one verified model between jobs; replace it when its inputs change."""
    def __init__(self):
        self.model = self.stats = self.audit = self.key = None
        self.generation = 0

    def acquire(self, entry, root):
        stats_path = root / entry['prepared'] / 'dataset_stats.json'
        key = (entry['checkpoint'], entry['sha256'], entry['prepared'],
               hashlib.sha256(stats_path.read_bytes()).hexdigest())
        reused = self.model is not None and self.key == key
        started = time.monotonic()
        if not reused:
            self.release()
            self.model, self.stats, self.audit = load_model(entry, root)
            self.key = key
            self.generation += 1
        audit = dict(self.audit, model_reused=reused, load_generation=self.generation,
                     worker_pid=os.getpid(), model_acquire_wall_s=time.monotonic() - started)
        return self.model, self.stats, audit

    def release(self):
        self.model = self.stats = self.audit = self.key = None
        # The placement hooks reference the model, so collect their cycles too.
        import gc
        gc.collect()
        import sys
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def rollout_with_stop(online, model, stats, case, request, stop_file):
    """Add cooperative cancellation around the unchanged rollout and actions."""
    original_simulator, original_infer = online.SkuSimulator, online.infer

    def check_stop():
        if stop_file.exists():
            raise RuntimeError('用户停止本次推理。')

    class CancellableSimulator(original_simulator):
        def step(self, action):
            check_stop()
            return super().step(action)

    def infer(*args, **kwargs):
        check_stop()
        return original_infer(*args, **kwargs)

    online.SkuSimulator, online.infer = CancellableSimulator, infer
    try:
        return online.rollout_sku(model, stats, case, request, request['action_seed'],
                                  denoise_steps=20, chunk_steps=16, max_steps=800,
                                  resample_noise=True)
    finally:
        online.SkuSimulator, online.infer = original_simulator, original_infer


def paused_processes(pause_record):
    """Allow only still-existing, identity-matched, SIGSTOP training processes.

    A terminated process or reboot does not permanently prevent future demos.
    A matching process that has resumed does prevent starting an inference job.
    """
    allowed = []
    if not pause_record.is_file():
        return allowed
    pause = json.loads(pause_record.read_text())
    for row in pause.get('paused_processes', []):
        try:
            raw = Path(f'/proc/{row["pid"]}/stat').read_text()
        except FileNotFoundError:
            continue
        fields = raw[raw.rfind(')') + 2:].split()
        if int(fields[19]) != row['start_ticks'] or fields[0] == 'Z':
            continue
        if fields[0] != 'T':
            raise RuntimeError(f'训练进程 {row["pid"]} 正在运行；请等待 GPU 空闲后推理。')
        allowed.append(row['pid'])
    return allowed


def check_gpu(pause_record):
    allowed = paused_processes(pause_record)
    result = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
        '--format=csv,noheader,nounits'], text=True)
    for line in result.splitlines():
        if not line.strip():
            continue
        pid = int(line.split(',', 1)[0].strip())
        if pid in allowed or pid == os.getpid():
            continue
        try:
            executable = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0', 1)[0].decode()
        except FileNotFoundError:
            continue
        if executable != '/opt/todesk/bin/ToDesk_Session':
            raise RuntimeError(f'GPU 正被进程 {pid} 使用；本次推理未启动。')
    return allowed


def checkpoint_in_ram(checkpoint, root):
    """Use the historical local lower, or SFTP to anonymous RAM for server data."""
    import torch
    checkpoint = checkpoint.resolve()
    relative = checkpoint.relative_to(root / 'runs')
    lower = root / '.runs_local_before_remote_20261109' / relative
    descriptor = None
    ssh_config = Path('/home/yhn/.ssh/fastwam_storage_config')
    if lower.is_file():
        stream = lower.open('rb')
    elif ssh_config.is_file():
        libc = ctypes.CDLL(None, use_errno=True)
        libc.memfd_create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
        libc.memfd_create.restype = ctypes.c_int
        descriptor = libc.memfd_create(b'fastwam_inference_checkpoint', 1)
        if descriptor < 0:
            raise OSError(ctypes.get_errno(), 'memfd_create')
        remote = '/fastwam_data/FastWAM_native_tcb710/runs/' + str(relative)
        if any(c in remote for c in ('"', '\\', '\n', '\r')):
            os.close(descriptor)
            raise ValueError('Invalid checkpoint path')
        try:
            subprocess.run(['sftp', '-F', str(ssh_config), '-B', '262144', '-R', '64',
                            '-b', '-', 'fastwam-storage'],
                           input=f'get "{remote}" "/proc/{os.getpid()}/fd/{descriptor}"\n',
                           text=True, check=True, timeout=600, stdout=subprocess.DEVNULL)
            stream = os.fdopen(os.dup(descriptor), 'rb')
        except BaseException:
            os.close(descriptor)
            raise
    else:
        stream = checkpoint.open('rb')
    try:
        sha = hashlib.sha256()
        while chunk := stream.read(8 * 1024 * 1024):
            sha.update(chunk)
        stream.seek(0)
        payload = torch.load(stream, map_location='cpu', weights_only=True)
    finally:
        stream.close()
        if descriptor is not None:
            os.close(descriptor)
    return payload, sha.hexdigest()


def load_model(entry, root):
    import torch
    import tcb710_native_model as native
    from tcb710_native_data import digest, prepared_stats
    checkpoint = (root / entry['checkpoint']).resolve()
    payload, sha = checkpoint_in_ram(checkpoint, root)
    if sha != entry['sha256']:
        raise ValueError('权重 SHA256 与登记值不同，拒绝加载。')
    prepared = (root / entry['prepared']).resolve()
    if Path(payload['prepared']).resolve() != prepared:
        raise ValueError('权重与归一化数据目录不匹配。')
    if digest(prepared / 'dataset_stats.json') != payload['stats_sha256']:
        raise ValueError('归一化统计与权重不匹配。')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.40)
    original_load, original_instantiate = torch.load, native.instantiate

    def cached_load(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).resolve() == checkpoint:
            return payload
        return original_load(path, *args, **kwargs)

    def cpu_instantiate(*args, **kwargs):
        kwargs['device'] = 'cpu'
        return original_instantiate(*args, **kwargs)

    torch.load, native.instantiate = cached_load, cpu_instantiate
    try:
        model = native.load_model(checkpoint, prediction_samples=1, inference_precision='bf16')
    finally:
        torch.load, native.instantiate = original_load, original_instantiate
    parameters = dict(model.named_parameters())
    for name, value in payload['trained_parameters'].items():
        if not torch.equal(parameters[name].detach(), value):
            raise ValueError(f'加载参数校验失败：{name}')
    parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    offloaded = {id(model.video_expert.blocks[i]) for i in range(24, 30)}
    for module in (model.action_expert, model.proprio_encoder, model.vae):
        module.to('cuda:0')
    for name, child in model.video_expert.named_children():
        if name != 'blocks':
            child.to('cuda:0')
    for block in model.video_expert.blocks:
        if id(block) not in offloaded:
            block.to('cuda:0')
    model.video_expert.freqs = tuple(v.to('cuda:0') for v in model.video_expert.freqs)
    for name, value in model.video_expert._buffers.items():
        if value is not None:
            model.video_expert._buffers[name] = value.to('cuda:0')
    model.device = torch.device('cuda:0')
    original_attention = model.mot._build_expert_attention_io
    original_post = model.mot._apply_expert_post_block_tensor

    def attention(*args, **kwargs):
        block = kwargs['block']
        if id(block) in offloaded:
            block.to('cuda:0')
        return original_attention(*args, **kwargs)

    def post(*args, **kwargs):
        block = kwargs['block']
        result = original_post(*args, **kwargs)
        if id(block) in offloaded:
            block.to('cpu')
        return result

    model.mot._build_expert_attention_io = attention
    model.mot._apply_expert_post_block_tensor = post
    return model, prepared_stats(prepared), dict(
        checkpoint_sha256=sha, selected_parameters_bitwise_verified=True,
        parameter_GiB=parameter_bytes / 2**30, offloaded_video_blocks=list(range(24, 30)),
        placement='CPU load; GPU BF16 compute; blocks24..29 return to CPU after use',
        full_resident_vs_offloaded_prediction_equivalence_tested=False)


def make_video(observations, path):
    import cv2
    import numpy as np

    def read_pair(obs):
        paths = obs['images']
        images = []
        for image_path in (paths.get('external_full', paths['external']), paths['wrist']):
            image = cv2.imdecode(np.frombuffer(Path(image_path).read_bytes(), dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
            if image is None or image.shape != (224, 224, 3):
                raise ValueError(f'视频帧读取失败：{image_path}')
            images.append(image)
        return images

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (448, 224))
    if not writer.isOpened():
        raise RuntimeError('VideoWriter could not open output')
    try:
        iterator = iter(observations)
        with ThreadPoolExecutor(max_workers=8) as pool:
            pending = deque()
            for _ in range(16):
                obs = next(iterator, None)
                if obs is None:
                    break
                pending.append(pool.submit(read_pair, obs))
            while pending:
                writer.write(np.concatenate(pending.popleft().result(), axis=1))
                obs = next(iterator, None)
                if obs is not None:
                    pending.append(pool.submit(read_pair, obs))
    finally:
        writer.release()
