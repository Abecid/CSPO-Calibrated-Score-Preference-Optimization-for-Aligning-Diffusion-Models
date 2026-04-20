#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse, json, os
from pathlib import Path
from typing import Dict, List, Tuple
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from diffusers import StableDiffusion3Pipeline, FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from peft import get_peft_model_state_dict
from calib_dspo.dataset import PreferencePairDataset, collate_pair_batch
from calib_dspo.losses import dspo_score_loss
from calib_dspo.rewards import RewardSuite
from calib_dspo.sd3_utils import add_sd3_lora, freeze_module, get_sigmas, sample_flow_timesteps, sd3_model_forward, vae_encode_sd3

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_model", required=True); p.add_argument("--pairs_jsonl", required=True); p.add_argument("--output_dir", required=True)
    p.add_argument("--resolution", type=int, default=512); p.add_argument("--train_batch_size", type=int, default=1); p.add_argument("--gradient_accumulation_steps", type=int, default=4); p.add_argument("--max_train_steps", type=int, default=500)
    p.add_argument("--learning_rate", type=float, default=1e-5); p.add_argument("--lr_warmup_steps", type=int, default=50); p.add_argument("--beta_dpo", type=float, default=5000.0); p.add_argument("--lora_rank", type=int, default=16); p.add_argument("--lora_alpha", type=int, default=16); p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--mixed_precision", default="bf16", choices=["no", "fp16", "bf16"]); p.add_argument("--device", default="cuda"); p.add_argument("--seed", type=int, default=0); p.add_argument("--gradient_checkpointing", action="store_true"); p.add_argument("--max_sequence_length", type=int, default=256)
    p.add_argument("--eval_prompts_file", default=None); p.add_argument("--eval_reward_specs", default=None); p.add_argument("--eval_every_steps", type=int, default=0); p.add_argument("--eval_num_prompts", type=int, default=16); p.add_argument("--eval_num_inference_steps", type=int, default=28); p.add_argument("--eval_guidance_scale", type=float, default=4.5); p.add_argument("--eval_resolution", type=int, default=512); p.add_argument("--eval_reward_device", default="cpu")
    p.add_argument("--wandb_project", default=None); p.add_argument("--wandb_run_name", default=None); p.add_argument("--wandb_entity", default=None); p.add_argument("--wandb_mode", default=None); p.add_argument("--save_every_steps", type=int, default=0)
    return p.parse_args()

def dtype_from_precision(mp): return torch.float16 if mp == "fp16" else (torch.bfloat16 if mp == "bf16" else torch.float32)
def text_encoders(pipe): return [m for m in [getattr(pipe, "text_encoder", None), getattr(pipe, "text_encoder_2", None), getattr(pipe, "text_encoder_3", None)] if m is not None]
def module_to(m, device, dtype=None):
    if m is not None: m.to(device=device, dtype=dtype) if dtype is not None else m.to(device=device)

@torch.no_grad()
def precompute_prompt_cache(pipe, prompts: List[str], device: torch.device, dtype: torch.dtype, max_sequence_length: int) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    for enc in text_encoders(pipe): module_to(enc, device, dtype)
    cache = {}; uniq = sorted(set(prompts)); bs = 8
    for i in tqdm(range(0, len(uniq), bs), desc="precomputing SD3 prompt embeddings"):
        batch = uniq[i:i+bs]
        pe, _, pooled, _ = pipe.encode_prompt(batch, prompt_2=None, prompt_3=None, device=device, do_classifier_free_guidance=False, max_sequence_length=max_sequence_length)
        for p, e, po in zip(batch, pe, pooled): cache[p] = (e.detach().cpu(), po.detach().cpu())
    for enc in text_encoders(pipe): enc.to("cpu")
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return cache

def get_batch_prompt_embeds(cache, prompts, device, dtype):
    return torch.stack([cache[p][0] for p in prompts]).to(device=device, dtype=dtype), torch.stack([cache[p][1] for p in prompts]).to(device=device, dtype=dtype)

def save_lora(pipe, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        StableDiffusion3Pipeline.save_lora_weights(save_directory=str(out_dir), transformer_lora_layers=get_peft_model_state_dict(pipe.transformer))
    except Exception:
        pipe.transformer.save_pretrained(str(out_dir))

@torch.no_grad()
def run_eval(pipe, args, step, reward_suite, prompts, device, dtype):
    pipe.transformer.eval()
    for enc in text_encoders(pipe): module_to(enc, device, dtype)
    images_all, prompts_all = [], []
    gen = torch.Generator(device=device).manual_seed(args.seed + step + 17)
    for prompt in tqdm(prompts[:args.eval_num_prompts], desc=f"eval step {step}", leave=False):
        imgs = pipe(prompt=prompt, negative_prompt="", num_inference_steps=args.eval_num_inference_steps, guidance_scale=args.eval_guidance_scale, height=args.eval_resolution, width=args.eval_resolution, generator=gen).images
        images_all += imgs; prompts_all += [prompt] * len(imgs)
    score_dict = reward_suite.score(prompts_all, images_all); metrics = {}
    for name, vals in score_dict.items():
        t = torch.tensor(vals, dtype=torch.float32); metrics[f"eval/{name}_mean"] = float(t.mean()); metrics[f"eval/{name}_std"] = float(t.std(unbiased=False))
    for enc in text_encoders(pipe): enc.to("cpu")
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    pipe.transformer.train(); return metrics

def main():
    args = parse_args()
    if args.wandb_mode: os.environ["WANDB_MODE"] = args.wandb_mode
    torch.manual_seed(args.seed); device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"); dtype = dtype_from_precision(args.mixed_precision); out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    wandb_run = None
    if args.wandb_project:
        import wandb
        kw = {"project": args.wandb_project, "name": args.wandb_run_name, "config": vars(args)}
        if args.wandb_entity: kw["entity"] = args.wandb_entity
        wandb_run = wandb.init(**kw)
    dataset = PreferencePairDataset(args.pairs_jsonl, resolution=args.resolution)
    loader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=2, drop_last=True, collate_fn=collate_pair_batch)
    pipe = StableDiffusion3Pipeline.from_pretrained(args.pretrained_model, torch_dtype=dtype)
    freeze_module(pipe.vae); [freeze_module(e) for e in text_encoders(pipe)]; freeze_module(pipe.transformer)
    pipe.transformer = add_sd3_lora(pipe.transformer, rank=args.lora_rank, alpha=args.lora_alpha)
    if args.gradient_checkpointing and hasattr(pipe.transformer, "gradient_checkpointing_enable"): pipe.transformer.gradient_checkpointing_enable()
    pipe.vae.to(device=device, dtype=dtype); pipe.transformer.to(device=device)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.pretrained_model, subfolder="scheduler"); pipe.scheduler.set_timesteps(pipe.scheduler.config.num_train_timesteps, device=device)
    prompt_cache = precompute_prompt_cache(pipe, [r["prompt"] for r in dataset.rows], device, dtype, args.max_sequence_length)
    trainable = [p for p in pipe.transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    lr_scheduler = get_scheduler("constant_with_warmup", optimizer=optimizer, num_warmup_steps=args.lr_warmup_steps, num_training_steps=args.max_train_steps)
    eval_prompts, eval_rewards = [], None
    if args.eval_prompts_file and args.eval_reward_specs and args.eval_every_steps > 0:
        eval_prompts = [x.strip() for x in Path(args.eval_prompts_file).read_text().splitlines() if x.strip()]
        eval_rewards = RewardSuite(args.eval_reward_specs, device=args.eval_reward_device)
    global_step = 0; accum = 0; pipe.transformer.train(); pbar = tqdm(total=args.max_train_steps, desc="training")
    while global_step < args.max_train_steps:
        for batch in loader:
            bsz = batch["pixel_values_w"].shape[0]
            pix = torch.cat([batch["pixel_values_w"], batch["pixel_values_l"]], dim=0).to(device=device, dtype=dtype)
            pair_weight = batch["weight"].to(device=device, dtype=torch.float32); preference_prob = batch["preference_prob"].to(device=device, dtype=torch.float32); prompts = batch["prompt"]
            pe, pooled = get_batch_prompt_embeds(prompt_cache, prompts, device, dtype); pe = pe.repeat(2, 1, 1); pooled = pooled.repeat(2, 1)
            with torch.no_grad(): latents = vae_encode_sd3(pipe.vae, pix).to(dtype=dtype)
            noise_h = torch.randn_like(latents[:bsz]); noise = torch.cat([noise_h, noise_h], dim=0)
            t_h = sample_flow_timesteps(pipe.scheduler, bsz, device); timesteps = torch.cat([t_h, t_h], dim=0)
            sigmas = get_sigmas(pipe.scheduler, timesteps, n_dim=latents.ndim, dtype=dtype, device=device)
            noisy = sigmas * noise + (1.0 - sigmas) * latents; target = noise - latents
            model_pred = sd3_model_forward(pipe.transformer, noisy, timesteps, pe, pooled)
            with torch.no_grad():
                ctx = pipe.transformer.disable_adapter() if hasattr(pipe.transformer, "disable_adapter") else torch.no_grad()
                with ctx: ref_pred = sd3_model_forward(pipe.transformer, noisy, timesteps, pe, pooled).detach()
            ld = dspo_score_loss(model_pred, ref_pred, target, pair_weight=pair_weight, preference_prob=preference_prob, beta_dpo=args.beta_dpo)
            (ld["loss"] / args.gradient_accumulation_steps).backward(); accum += 1
            if accum % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm); optimizer.step(); lr_scheduler.step(); optimizer.zero_grad(set_to_none=True); global_step += 1; pbar.update(1)
                metrics = {"train/loss": float(ld["loss"].detach().cpu()), "train/implicit_acc": float(ld["implicit_acc"].cpu()), "train/model_mse": float(ld["model_mse"].cpu()), "train/ref_mse": float(ld["ref_mse"].cpu()), "train/inside_mean": float(ld["inside_mean"].cpu()), "train/sigmoid_mean": float(ld["sigmoid_mean"].cpu()), "train/pair_weight_mean": float(pair_weight.mean().detach().cpu()), "train/preference_prob_mean": float(preference_prob.mean().detach().cpu()), "train/lr": float(lr_scheduler.get_last_lr()[0])}
                if wandb_run is not None:
                    import wandb; wandb.log(metrics, step=global_step)
                pbar.set_postfix(loss=metrics["train/loss"], acc=metrics["train/implicit_acc"])
                if args.save_every_steps and global_step % args.save_every_steps == 0: save_lora(pipe, out_dir / f"lora_step_{global_step}")
                if eval_rewards is not None and global_step % args.eval_every_steps == 0:
                    em = run_eval(pipe, args, global_step, eval_rewards, eval_prompts, device, dtype)
                    with (out_dir / "eval_metrics.jsonl").open("a") as f: f.write(json.dumps({"step": global_step, **em}) + "\n")
                    if wandb_run is not None:
                        import wandb; wandb.log(em, step=global_step)
            if global_step >= args.max_train_steps: break
    pbar.close(); save_lora(pipe, out_dir / "lora"); (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    if wandb_run is not None: wandb_run.finish()
    print(f"Saved final LoRA to {out_dir / 'lora'}")
if __name__ == "__main__": main()
