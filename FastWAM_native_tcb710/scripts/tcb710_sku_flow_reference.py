"""An explicit, optional fixed-reference regularizer for the existing flow loss."""
import torch


def reference_penalty(prediction, noised_actions, timesteps, entry, sample, scheduler,
                      first_action_weight, weighted_action_steps, gripper_loss_weight,
                      xyz_loss_weights):
    # A reference generated for another noise, time or sampled state is invalid.
    # Episode/frame identity is independently checked by the training loop.
    for current, key in ((noised_actions, 'latents_action'), (timesteps, 'timestep_action')):
        expected = entry[key]
        assert current.shape == expected.shape and current.dtype == expected.dtype, key
        assert torch.equal(current.detach().cpu(), expected), key
    reference = entry['prediction'].to(device=prediction.device, dtype=prediction.dtype)
    assert reference.shape == prediction.shape and torch.isfinite(reference).all()
    squared = (prediction.float() - reference.float()).square()
    if gripper_loss_weight == 1. and xyz_loss_weights is None:
        error = squared.mean(-1)
    else:
        weights = torch.ones(7, device=prediction.device, dtype=squared.dtype)
        weights[-1] = gripper_loss_weight
        if xyz_loss_weights is not None:
            weights[:3] = torch.as_tensor(xyz_loss_weights, device=prediction.device, dtype=weights.dtype)
        error = (squared * weights).sum(-1) / weights.sum()
    valid = (~sample['action_is_pad']).to(device=prediction.device, dtype=error.dtype)
    if first_action_weight != 1.:
        valid = valid.clone()
        valid[:, :weighted_action_steps] *= first_action_weight
    per_sample = (error * valid).sum(1) / valid.sum(1).clamp_min(1)
    weight = scheduler.training_weight(timesteps).to(per_sample)
    penalty = (per_sample * weight).mean()
    assert torch.isfinite(penalty)
    return penalty
