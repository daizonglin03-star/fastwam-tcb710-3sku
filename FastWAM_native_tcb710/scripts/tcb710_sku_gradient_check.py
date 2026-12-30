#!/usr/bin/env python3
"""Inspect selected original parameter gradients during a separate training check.

This wrapper never changes gradients, the optimizer, or inference. Pass the
ordinary native training CLI after --. Its weights are numerical-check artifacts.
"""
import argparse
from pathlib import Path
import runpy
import sys

import torch

from tcb710_native_data import ROOT, digest, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--parameter-prefix', required=True)
    parser.add_argument('training_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    train_args = args.training_args
    if train_args and train_args[0] == '--':
        train_args = train_args[1:]
    output = Path(train_args[train_args.index('--out')+1])
    assert '--smoke' in train_args and '--online-every' in train_args
    assert train_args[train_args.index('--online-every')+1] == '0'
    assert not args.audit.exists()
    original = torch.nn.utils.clip_grad_norm_
    records = []

    def inspect(parameters, *clip_args, **clip_kwargs):
        parameters = list(parameters)
        config = read(output/'run_config.json')
        names = config['trainable_names']
        assert len(names) == len(parameters)
        selected = [(n, p) for n, p in zip(names, parameters)
                    if n.startswith(args.parameter_prefix)]
        assert selected, args.parameter_prefix
        gradients = {}
        for name, parameter in selected:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            gradients[name] = float(parameter.grad.norm())
        assert all(value > 0 for value in gradients.values()), gradients
        records.append(dict(step=len(records)+1, gradient_norms_before_clip=gradients,
                            selected_parameter_elements=sum(p.numel() for _, p in selected)))
        write(args.audit, dict(completed=False, records=records))
        return original(parameters, *clip_args, **clip_kwargs)

    torch.nn.utils.clip_grad_norm_ = inspect
    try:
        sys.argv = [str(ROOT/'scripts/tcb710_native_train.py'), *train_args]
        runpy.run_path(sys.argv[0], run_name='__main__')
    finally:
        torch.nn.utils.clip_grad_norm_ = original
    config = read(output/'run_config.json')
    summary = read(output/'summary.json')
    assert summary['completed'] and summary['steps'] == len(records)
    write(args.audit, dict(completed=True, numerical_check_only=True,
        not_used_as_formal_training_initialization=True,
        original_network_only=True, no_gradients_modified=True,
        parameter_prefix=args.parameter_prefix,
        selected_parameters=records[0]['selected_parameter_elements'],
        updates=len(records), peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,
        records=records, configuration_sha256=digest(output/'run_config.json'),
        checkpoint_sha256=digest(Path(summary['checkpoint'])),
        wrapper_source_sha256=digest(Path(__file__))))
    print('[GRADIENT CHECK]', len(records), args.parameter_prefix, flush=True)


if __name__ == '__main__':
    main()
