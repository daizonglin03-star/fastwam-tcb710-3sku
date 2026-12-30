#!/usr/bin/env python3
"""Losslessly archive inactive checkpoints, verifying exact restoration first."""
import argparse
import hashlib
from pathlib import Path
import subprocess

from tcb710_native_data import digest, read, write


def decoded_hash(archive):
    h = hashlib.sha256()
    proc = subprocess.Popen(['zstd', '-q', '-d', '-c', str(archive)], stdout=subprocess.PIPE)
    try:
        for block in iter(lambda: proc.stdout.read(8*1024*1024), b''):
            h.update(block)
    finally:
        proc.stdout.close()
    assert proc.wait() == 0
    return h.hexdigest()


def archive_checkpoint(path):
    path = path.resolve()
    assert path.is_file() and path.suffix == '.pt'
    archive = path.with_suffix('.pt.zst')
    metadata = path.with_suffix('.pt.archive.json')
    assert not archive.exists() and not metadata.exists()
    original_hash, original_bytes = digest(path), path.stat().st_size
    subprocess.run(['zstd', '-q', '-T2', '-6', '--no-progress', str(path), '-o', str(archive)], check=True)
    assert decoded_hash(archive) == original_hash
    proof = dict(format='lossless_zstd_checkpoint_archive_v1', original_path=str(path),
        original_sha256=original_hash, original_bytes=original_bytes,
        archive_path=str(archive), archive_sha256=digest(archive), archive_bytes=archive.stat().st_size,
        decoded_sha256_verified=True,
        restore_command=f'python scripts/tcb710_sku_checkpoint_archive.py --restore {path}')
    write(metadata, proof)
    assert read(metadata)['original_sha256'] == original_hash
    path.unlink()
    print('[ARCHIVED]', path, 'released_GiB=', round((original_bytes-archive.stat().st_size)/2**30, 3), flush=True)


def restore_checkpoint(path):
    path = path.resolve()
    assert not path.exists()
    archive = path.with_suffix('.pt.zst')
    metadata = read(path.with_suffix('.pt.archive.json'))
    assert digest(archive) == metadata['archive_sha256']
    temporary = path.with_suffix('.pt.restoring')
    assert not temporary.exists()
    subprocess.run(['zstd', '-q', '-d', str(archive), '-o', str(temporary)], check=True)
    assert temporary.stat().st_size == metadata['original_bytes']
    assert digest(temporary) == metadata['original_sha256']
    temporary.rename(path)
    print('[RESTORED]', path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--archive', type=Path, nargs='+')
    mode.add_argument('--restore', type=Path, nargs='+')
    a = p.parse_args()
    for path in a.archive or a.restore:
        (archive_checkpoint if a.archive else restore_checkpoint)(path)


if __name__ == '__main__':
    main()
