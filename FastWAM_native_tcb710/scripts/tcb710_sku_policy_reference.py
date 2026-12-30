"""Training-only frozen policy outputs on recovered successful train states."""
from pathlib import Path
import numpy as np
import torch
from tcb710_native_data import (read, digest, normalizers, image_from_observation, text_context,
                               image_preprocessing_contract)


class PolicyReference:
    def __init__(self, path, stats, manifest, checkpoint_hash):
        self.path = Path(path)
        self.payload = read(self.path)
        assert self.payload['format'] == 'frozen_policy_reference_current_RGB_state8_v1'
        assert self.payload['training_reference_only'] and not self.payload['expert_labels']
        assert self.payload['labels_generated_from_exact_cached_inputs']
        assert self.payload['checkpoint_sha256'] == checkpoint_hash
        assert self.payload['stats_sha256'] == manifest['stats_sha256']
        self.rows = self.payload['rows']
        assert self.rows
        allowed = {r['layout_fingerprint'] for r in manifest['train']}
        forbidden = {r['layout_fingerprint'] for r in manifest['val']}
        self.by_sku = {}
        requests = {r['source_trial']:read(Path(r['source_trial']) / 'scene_request.json') for r in self.rows}
        assert all(q['split'] == 'train' and
            image_preprocessing_contract(q) == image_preprocessing_contract(manifest)
            for q in requests.values())
        for index, row in enumerate(self.rows):
            assert row['layout_fingerprint'] in allowed and row['layout_fingerprint'] not in forbidden
            for key, path in row['images'].items():
                assert digest(path) == row['image_sha256'][key]
            assert np.asarray(row['reference_prefix16']).shape == (16, 7)
            self.by_sku.setdefault(row['target_sku'], []).append(index)
        assert len(self.by_sku) == 3
        self.skus = sorted(self.by_sku)
        self.state_norm, self.action_norm = normalizers(stats)
        self.texts = {instruction:text_context(instruction) for instruction in {r['instruction'] for r in self.rows}}

    def get(self, index):
        row = self.rows[index]
        action = torch.zeros((1, 32, 7), dtype=torch.float32)
        action[0, :16] = self.action_norm.forward(torch.tensor(row['reference_prefix16'], dtype=torch.float32))
        pad = torch.ones((1, 32), dtype=torch.bool)
        pad[:, :16] = False
        text = self.texts[row['instruction']]
        return dict(image=image_from_observation(row['images']).unsqueeze(0),
            state=self.state_norm.forward(torch.tensor(row['measured_state8'], dtype=torch.float32)).unsqueeze(0),
            action=action, action_is_pad=pad,
            context=text['context'].unsqueeze(0), context_mask=text['mask'].bool().unsqueeze(0)), row['noise_seed']

    def sample_index(self, rng):
        # Keep the reference mixture balanced across SKU, independent of how
        # many successful source trajectories each SKU happened to provide.
        sku = self.skus[int(rng.integers(len(self.skus)))]
        choices = self.by_sku[sku]
        return choices[int(rng.integers(len(choices)))]


@torch.no_grad()
def accumulate_capped_reference_gradients(parameters, masters, maximum_norm):
    """Add a separately capped weighted reference gradient to FP32 experts.

    Loss weights and final global gradient clipping remain the caller's job.
    This is an explicit optimizer extension, disabled unless selected.
    """
    import math
    parameters, masters = list(parameters), list(masters)
    assert len(parameters) == len(masters) > 0
    assert math.isfinite(maximum_norm) and maximum_norm > 0
    reference_squared = expert_squared = 0.
    for parameter, master in zip(parameters, masters):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        reference_squared += float(parameter.grad.detach().float().norm())**2
        if master.grad is not None:
            assert master.grad.dtype == torch.float32 and torch.isfinite(master.grad).all()
            expert_squared += float(master.grad.norm())**2
    reference_norm = math.sqrt(reference_squared)
    expert_norm = math.sqrt(expert_squared)
    assert math.isfinite(reference_norm) and math.isfinite(expert_norm)
    scale = min(1., maximum_norm / (reference_norm + 1e-6))
    for parameter, master in zip(parameters, masters):
        gradient = parameter.grad.detach().to(device=master.device, dtype=torch.float32)
        parameter.grad = None
        if master.grad is None:
            master.grad = gradient.mul_(scale)
        else:
            master.grad.add_(gradient, alpha=scale)
    return dict(expert_accumulated_gradient_norm=expert_norm,
        weighted_reference_gradient_norm_before_cap=reference_norm,
        reference_max_grad_norm=maximum_norm, reference_gradient_scale=scale,
        weighted_reference_gradient_norm_after_cap=reference_norm*scale)
