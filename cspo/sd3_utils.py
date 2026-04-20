from __future__ import annotations
import torch
from peft import LoraConfig, get_peft_model

FDFO_SD3_LORA_TARGET_MODULES = ["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out", "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v"]

def add_sd3_lora(transformer, rank: int = 16, alpha: int = 16):
    cfg = LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=FDFO_SD3_LORA_TARGET_MODULES)
    transformer = get_peft_model(transformer, cfg)
    for p in transformer.parameters():
        if p.requires_grad: p.data = p.data.float()
    return transformer

def freeze_module(module):
    module.requires_grad_(False); return module

def vae_encode_sd3(vae, pixel_values: torch.Tensor) -> torch.Tensor:
    latents = vae.encode(pixel_values).latent_dist.sample()
    scaling = getattr(vae.config, "scaling_factor", 1.0); shift = getattr(vae.config, "shift_factor", 0.0)
    return (latents - shift) * scaling

def get_sigmas(noise_scheduler, timesteps: torch.Tensor, n_dim: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    sigmas = noise_scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = noise_scheduler.timesteps.to(device=device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps.to(device)]
    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim: sigma = sigma.unsqueeze(-1)
    return sigma

def sample_flow_timesteps(noise_scheduler, batch_size: int, device: torch.device) -> torch.Tensor:
    n = noise_scheduler.config.num_train_timesteps
    indices = torch.randint(0, n, (batch_size,), device=device).long()
    return noise_scheduler.timesteps.to(device=device)[indices]

def sd3_model_forward(transformer, hidden_states, timesteps, prompt_embeds, pooled_prompt_embeds):
    return transformer(hidden_states=hidden_states, timestep=timesteps, encoder_hidden_states=prompt_embeds, pooled_projections=pooled_prompt_embeds, return_dict=False)[0]
