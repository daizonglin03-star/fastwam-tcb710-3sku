#!/usr/bin/env python3
"""Average existing original parameter tensors; deployment uses one model."""
import argparse
from pathlib import Path
import torch
from tcb710_native_data import digest, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    assert len(args.checkpoint) >= 2 and not args.out.exists()
    payloads = [torch.load(path, map_location='cpu', weights_only=True, mmap=True)
                for path in args.checkpoint]
    first = payloads[0]
    assert first['format'] == 'fastwam_tcb710_native_v1'
    for other in payloads[1:]:
        for field in ['format', 'architecture', 'model_source_sha256', 'stats_sha256', 'prepared']:
            assert other[field] == first[field], field
        assert other['trained_parameters'].keys() == first['trained_parameters'].keys()
    merged = dict(first)
    merged['trained_parameters'] = {}
    for name, original in first['trained_parameters'].items():
        value = torch.zeros_like(original, dtype=torch.float32)
        for payload in payloads:
            tensor = payload['trained_parameters'][name]
            assert tensor.shape == original.shape and tensor.dtype == original.dtype
            value.add_(tensor.float(), alpha=1 / len(payloads))
        merged['trained_parameters'][name] = value.to(original.dtype)
    proof = dict(method='uniform_FP32_parameter_average_then_original_dtype',
                 source_checkpoints=[dict(path=str(path.resolve()), sha256=digest(path), step=x['step'])
                                     for path, x in zip(args.checkpoint, payloads)],
                 added_parameter_keys=0, deployment_models=1,
                 trained_tensor_count=len(merged['trained_parameters']))
    merged['weight_average'] = proof
    merged['validation_loss'] = None  # Must actually evaluate these averaged weights.
    merged['training_config'] = dict(first['training_config'], weight_average=proof)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, args.out)
    proof.update(checkpoint=str(args.out.resolve()), checkpoint_sha256=digest(args.out))
    write(args.out.with_suffix('.json'), proof)
    print(proof, flush=True)


if __name__ == '__main__':
    main()
