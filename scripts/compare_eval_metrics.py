#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse, json
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(); p.add_argument("--baseline_json", required=True); p.add_argument("--method_json", nargs="+", required=True); return p.parse_args()

def main():
    args = parse_args(); base = json.loads(Path(args.baseline_json).read_text()); print(f"Baseline: {args.baseline_json}")
    for mj in args.method_json:
        met = json.loads(Path(mj).read_text()); print(f"\nMethod: {mj}")
        for k in sorted(set(base) & set(met)):
            if k.endswith("/mean"): print(f"  {k}: {met[k]:.6f}  baseline={base[k]:.6f}  delta={met[k]-base[k]:+.6f}")
if __name__ == "__main__": main()
