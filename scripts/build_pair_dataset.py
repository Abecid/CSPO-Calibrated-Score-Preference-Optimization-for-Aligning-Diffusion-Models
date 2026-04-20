#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse, json
from pathlib import Path
from calib_dspo.data import jsonl_read, jsonl_write
from calib_dspo.pair_building import calibrated_reward_pair, compute_reward_stats, human_baseline_pair

def parse_args():
    p = argparse.ArgumentParser(); p.add_argument("--mode", required=True, choices=["baseline", "calib_dspo", "calib_dspo_plus", "raw_margin"]); p.add_argument("--raw_pairs_jsonl", required=True); p.add_argument("--scores_jsonl", default=None); p.add_argument("--output_jsonl", required=True); p.add_argument("--reward_specs", default="pickscore,clipscore"); p.add_argument("--calibration_temperature", type=float, default=0.1); p.add_argument("--min_confidence", type=float, default=0.05); p.add_argument("--disagreement_penalty", type=float, default=0.25); p.add_argument("--max_pair_weight", type=float, default=5.0); p.add_argument("--drop_ambiguous", action="store_true"); return p.parse_args()

def main():
    args = parse_args(); raw_rows = jsonl_read(args.raw_pairs_jsonl); raw_by_id = {str(r["pair_id"]): r for r in raw_rows}
    if args.mode == "baseline":
        pairs = [human_baseline_pair(r) for r in raw_rows]; jsonl_write(args.output_jsonl, pairs); print(f"Wrote {len(pairs)} baseline pairs to {args.output_jsonl}"); return
    if not args.scores_jsonl: raise ValueError("--scores_jsonl required for reward-derived modes")
    score_rows = jsonl_read(args.scores_jsonl); reward_names = [s.strip().lower() for s in args.reward_specs.split(",") if s.strip()]; stats = compute_reward_stats(score_rows, reward_names); pairs = []
    for scored in score_rows:
        raw = raw_by_id[str(scored["pair_id"])]
        pair = calibrated_reward_pair(raw, scored, reward_names, stats, temperature=args.calibration_temperature, min_confidence=0.0 if args.mode == "raw_margin" else args.min_confidence, disagreement_penalty=0.0 if args.mode == "raw_margin" else args.disagreement_penalty, max_pair_weight=args.max_pair_weight, drop_ambiguous=args.drop_ambiguous, pareto_only=(args.mode == "calib_dspo_plus"))
        if pair:
            pair.source = args.mode
            if args.mode == "raw_margin": pair.preference_prob = 1.0
            pairs.append(pair)
    jsonl_write(args.output_jsonl, pairs); stats_path = Path(args.output_jsonl).with_suffix(".reward_stats.json"); stats_path.write_text(json.dumps(stats, indent=2)); print(f"Wrote {len(pairs)} {args.mode} pairs to {args.output_jsonl}")
if __name__ == "__main__": main()
