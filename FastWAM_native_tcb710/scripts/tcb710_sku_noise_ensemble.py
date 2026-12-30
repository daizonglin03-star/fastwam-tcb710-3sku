"""Explicit Monte Carlo mean of original current-observation policy samples."""
import numpy as np
import torch


def member_seeds(seed, count):
    assert count in (1,4)
    return [int(seed)] + [int(np.random.default_rng([int(seed),710,member]).integers(0,2**31-1)) for member in range(1,count)]


@torch.inference_mode()
def infer_mean(model,image,measured_state8,state_norm,action_norm,text,seed,steps,
               fp32_flow=False,relative_position=False):
    from tcb710_native_model import condition
    count=model.tcb710_prediction_samples
    assert count==4 and fp32_flow
    state=torch.as_tensor(measured_state8,dtype=torch.float32)
    assert state.shape==(8,) and torch.isfinite(state).all()
    sample=dict(image=image.unsqueeze(0),state=state_norm.forward(state).unsqueeze(0),
        context=text['context'].unsqueeze(0),context_mask=text['mask'].bool().unsqueeze(0))
    conditioned=condition(model,sample)
    schedule=model.infer_action_scheduler.build_inference_schedule(num_inference_steps=steps,device=model.device,dtype=torch.float32)
    outputs=[]
    for noise_seed in member_seeds(seed,count):
        generator=torch.Generator(device='cpu').manual_seed(noise_seed)
        latents=torch.randn((1,32,7),generator=generator,dtype=torch.float32).to(model.device)
        for timestep,delta in zip(*schedule):
            prediction=model._denoise_action_with_video_cache(latents_action=latents.to(model.torch_dtype),
                timestep_action=timestep.unsqueeze(0).to(model.torch_dtype),**conditioned)
            latents=model.infer_action_scheduler.step(prediction.float(),delta,latents)
        outputs.append(latents[0].cpu())
    action=action_norm.backward(torch.stack(outputs).mean(0)).numpy()
    if relative_position:action[:,:3]+=np.asarray(measured_state8[:3],dtype=np.float32)
    assert action.shape==(32,7) and np.isfinite(action).all()
    return action
