#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from PIL import Image
from tqdm import tqdm
from calib_dspo.data import jsonl_read, jsonl_write
from calib_dspo.rewards import RewardSuite

def parse_args():
    p = argparse.ArgumentParser(); p.add_argument("--raw_pairs_jsonl", required=True); p.add_argument("--output_jsonl", required=True); p.add_argument("--reward_specs", required=True); p.add_argument("--device", default="cuda"); p.add_argument("--batch_size", type=int, default=8); return p.parse_args()

def main():
    args = parse_args(); rows = jsonl_read(args.raw_pairs_jsonl); rewards = RewardSuite(args.reward_specs, device=args.device); out_rows = []
    for start in tqdm(range(0, len(rows), args.batch_size), desc="scoring pairs"):
        batch = rows[start:start + args.batch_size]; prompts = []; images = []
        for r in batch:
            prompts += [r["prompt"], r["prompt"]]
            images += [Image.open(r["image0_path"]).convert("RGB"), Image.open(r["image1_path"]).convert("RGB")]
        score_dict = rewards.score(prompts, images)
        for i, r in enumerate(batch):
            out_rows.append({"pair_id": r["pair_id"], "scores": {"image0": {name: float(vals[2*i]) for name, vals in score_dict.items()}, "image1": {name: float(vals[2*i+1]) for name, vals in score_dict.items()}}})
    jsonl_write(args.output_jsonl, out_rows); print(f"Wrote reward scores for {len(out_rows)} pairs to {args.output_jsonl}")
if __name__ == "__main__": main()
