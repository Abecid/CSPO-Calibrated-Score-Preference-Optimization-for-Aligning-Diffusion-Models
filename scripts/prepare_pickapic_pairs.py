#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
from calib_dspo.data import RawPairRecord, get_first_existing, jsonl_write, save_image

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_name", default="yuvalkirstain/pickapic_v1")
    p.add_argument("--split", default="train")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--streaming", action="store_true")
    return p.parse_args()

def main():
    args = parse_args(); out = Path(args.output_dir); img_dir = out / "images"; img_dir.mkdir(parents=True, exist_ok=True)
    ds_all = load_dataset(args.dataset_name, streaming=args.streaming)
    if args.split not in ds_all:
        avail = list(ds_all.keys()); split = "train" if "train" in avail else avail[0]
        print(f"Requested split {args.split!r} not found. Using {split!r}. Available={avail}")
    else: split = args.split
    ds = ds_all[split]
    if not args.streaming:
        ds = ds.shuffle(seed=args.seed)
    rows = []; n = 0
    iterator = ds if args.streaming else range(len(ds))
    for item in tqdm(iterator, desc="materializing Pick-a-Pic pairs"):
        ex = item if args.streaming else ds[item]
        try: label = int(ex.get("label_0"))
        except Exception: continue
        if label not in (0, 1): continue
        prompt = str(get_first_existing(ex, ["caption", "prompt", "text"]))
        jpg0 = get_first_existing(ex, ["jpg_0", "image_0", "image0"])
        jpg1 = get_first_existing(ex, ["jpg_1", "image_1", "image1"])
        pair_id = f"{split}_{n:08d}"; p0 = img_dir / f"{pair_id}_0.jpg"; p1 = img_dir / f"{pair_id}_1.jpg"
        save_image(jpg0, p0); save_image(jpg1, p1)
        rows.append(RawPairRecord(pair_id, prompt, str(p0), str(p1), label, split, {"dataset_name": args.dataset_name}))
        n += 1
        if args.max_samples and n >= args.max_samples: break
    out_jsonl = out / "raw_pairs.jsonl"; jsonl_write(out_jsonl, rows)
    print(f"Wrote {len(rows)} pairs to {out_jsonl}")
if __name__ == "__main__": main()
