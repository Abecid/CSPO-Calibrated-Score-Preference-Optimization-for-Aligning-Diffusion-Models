#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse, json
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
from tqdm import tqdm
from diffusers import StableDiffusion3Pipeline
from calib_dspo.rewards import RewardSuite

def parse_args():
    p = argparse.ArgumentParser(); p.add_argument("--pretrained_model", required=True); p.add_argument("--lora_path", default=None); p.add_argument("--prompts_file", required=True); p.add_argument("--output_dir", required=True); p.add_argument("--reward_specs", required=True); p.add_argument("--device", default="cuda"); p.add_argument("--mixed_precision", default="bf16", choices=["fp16", "bf16", "no"]); p.add_argument("--num_prompts", type=int, default=64); p.add_argument("--num_images_per_prompt", type=int, default=1); p.add_argument("--num_inference_steps", type=int, default=28); p.add_argument("--guidance_scale", type=float, default=4.5); p.add_argument("--resolution", type=int, default=512); p.add_argument("--seed", type=int, default=0); p.add_argument("--wandb_project", default=None); p.add_argument("--wandb_run_name", default=None); p.add_argument("--wandb_step", type=int, default=None); return p.parse_args()

def dtype_from_precision(mp): return torch.float16 if mp == "fp16" else (torch.bfloat16 if mp == "bf16" else torch.float32)
def load_prompts(path, n): return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()][:n]

def main():
    args = parse_args(); out = Path(args.output_dir); img_dir = out / "images"; img_dir.mkdir(parents=True, exist_ok=True); prompts = load_prompts(args.prompts_file, args.num_prompts); dtype = dtype_from_precision(args.mixed_precision)
    pipe = StableDiffusion3Pipeline.from_pretrained(args.pretrained_model, torch_dtype=dtype)
    if args.lora_path: pipe.load_lora_weights(args.lora_path)
    pipe.to(args.device); pipe.set_progress_bar_config(disable=True)
    rewards = RewardSuite(args.reward_specs, device=args.device); gen = torch.Generator(device=args.device).manual_seed(args.seed)
    rows = []; all_scores: Dict[str, List[float]] = {name: [] for name in rewards.names}
    for pi, prompt in enumerate(tqdm(prompts, desc="eval generation")):
        images = pipe(prompt=[prompt] * args.num_images_per_prompt, negative_prompt=[""] * args.num_images_per_prompt, num_inference_steps=args.num_inference_steps, guidance_scale=args.guidance_scale, height=args.resolution, width=args.resolution, generator=gen).images
        score_dict = rewards.score([prompt] * len(images), images)
        for ii, image in enumerate(images):
            image_path = img_dir / f"prompt_{pi:05d}_{ii:02d}.jpg"; image.save(image_path, quality=95)
            row_scores = {name: float(vals[ii]) for name, vals in score_dict.items()}
            for name, val in row_scores.items(): all_scores[name].append(val)
            rows.append({"prompt": prompt, "image_path": str(image_path), "scores": row_scores})
    metrics = {}
    for name, vals in all_scores.items():
        arr = np.asarray(vals, dtype=np.float64); metrics[f"{name}/mean"] = float(arr.mean()); metrics[f"{name}/std"] = float(arr.std()); metrics[f"{name}/n"] = int(arr.size)
    (out / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n"); (out / "metrics.json").write_text(json.dumps(metrics, indent=2)); print(json.dumps(metrics, indent=2))
    if args.wandb_project:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.wandb_run_name, reinit=True); wandb.log({f"eval/{k}": v for k, v in metrics.items()}, step=args.wandb_step); run.finish()
if __name__ == "__main__": main()
