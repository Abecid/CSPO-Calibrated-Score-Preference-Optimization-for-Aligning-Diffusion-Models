#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
PROMPT_COLUMNS = ["caption", "prompt", "text", "instruction"]

def parse_args():
    p = argparse.ArgumentParser(); p.add_argument("--dataset_name", required=True); p.add_argument("--split", default="validation"); p.add_argument("--output_txt", required=True); p.add_argument("--max_prompts", type=int, default=256); p.add_argument("--seed", type=int, default=0); return p.parse_args()

def extract_prompt(row):
    for c in PROMPT_COLUMNS:
        if c in row and row[c] is not None:
            val = row[c]
            if isinstance(val, str): return val
            if isinstance(val, list) and val and isinstance(val[0], str): return val[0]
    for _, v in row.items():
        if isinstance(v, str) and len(v.split()) >= 3: return v
    return None

def main():
    args = parse_args(); ds_all = load_dataset(args.dataset_name); avail = list(ds_all.keys())
    split = args.split if args.split in avail else ("test" if "test" in avail else ("validation" if "validation" in avail else avail[0]))
    if split != args.split: print(f"Requested split {args.split!r} not found. Using {split!r}. Available={avail}")
    ds = ds_all[split]
    try: ds = ds.shuffle(seed=args.seed)
    except Exception: pass
    prompts = []
    for ex in tqdm(ds, desc=f"extracting prompts from {args.dataset_name}:{split}"):
        p = extract_prompt(ex)
        if p and p not in prompts: prompts.append(p)
        if args.max_prompts and len(prompts) >= args.max_prompts: break
    if not prompts: raise RuntimeError(f"Could not extract prompts. Columns={ds.column_names}")
    out = Path(args.output_txt); out.parent.mkdir(parents=True, exist_ok=True); out.write_text("\n".join(prompts) + "\n")
    print(f"Wrote {len(prompts)} prompts to {out}")
if __name__ == "__main__": main()
