from __future__ import annotations
import math
from typing import Any, Dict, List, Sequence
import numpy as np
from .data import PairRecord

def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x); return 1.0 / (1.0 + z)
    z = math.exp(x); return z / (1.0 + z)

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def compute_reward_stats(score_rows: Sequence[Dict[str, Any]], reward_names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    vals = {r: [] for r in reward_names}
    for row in score_rows:
        for side in ("image0", "image1"):
            for r in reward_names:
                vals[r].append(float(row["scores"][side][r]))
    return {r: {"mean": float(np.mean(xs)), "std": float(np.std(xs) + 1e-12)} for r, xs in vals.items()}

def norm_scores(scores: Dict[str, float], stats: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    out = {}
    for k, v in scores.items():
        st = stats.get(k, {"mean": 0.0, "std": 1.0})
        out[k] = (float(v) - st["mean"]) / max(st["std"], 1e-8)
    return out

def human_baseline_pair(raw: Dict[str, Any]) -> PairRecord:
    label = int(raw["label_0"])
    if label == 1: w, l = raw["image0_path"], raw["image1_path"]
    elif label == 0: w, l = raw["image1_path"], raw["image0_path"]
    else: raise ValueError("Ties must be filtered before baseline pair creation")
    return PairRecord(str(raw["pair_id"]), raw["prompt"], w, l, 1.0, 1.0, "human_baseline", {"label_0": label})

def calibrated_reward_pair(raw: Dict[str, Any], scored: Dict[str, Any], reward_names: Sequence[str], stats: Dict[str, Dict[str, float]], temperature: float = 0.1, min_confidence: float = 0.05, disagreement_penalty: float = 0.25, max_pair_weight: float = 5.0, drop_ambiguous: bool = False, pareto_only: bool = False) -> PairRecord | None:
    s0_raw = {r: float(scored["scores"]["image0"][r]) for r in reward_names}
    s1_raw = {r: float(scored["scores"]["image1"][r]) for r in reward_names}
    s0, s1 = norm_scores(s0_raw, stats), norm_scores(s1_raw, stats)
    probs, signs = [], []
    for r in reward_names:
        p0 = sigmoid((s0[r] - s1[r]) / max(temperature, 1e-8))
        probs.append(p0); signs.append(1 if p0 > 0.5 else (-1 if p0 < 0.5 else 0))
    arr = np.asarray(probs, dtype=np.float64)
    p0_mean, p0_var = float(arr.mean()), float(arr.var())
    if len(signs) <= 1: agreement = 1.0
    else:
        majority = 1 if p0_mean >= 0.5 else -1
        agreement = sum(1 for s in signs if s == majority) / float(len(signs))
    adjusted_p0 = clamp(p0_mean - disagreement_penalty * p0_var * (1 if p0_mean >= 0.5 else -1), 0.0, 1.0)
    if pareto_only and len(reward_names) > 1:
        image0_dom = all(s0[r] >= s1[r] for r in reward_names) and any(s0[r] > s1[r] for r in reward_names)
        image1_dom = all(s1[r] >= s0[r] for r in reward_names) and any(s1[r] > s0[r] for r in reward_names)
        if not (image0_dom or image1_dom):
            if drop_ambiguous: return None
            agreement *= 0.25
    confidence = abs(adjusted_p0 - 0.5) * 2.0
    if confidence < min_confidence and drop_ambiguous: return None
    weight = clamp(confidence * agreement, 1e-4, max_pair_weight)
    if adjusted_p0 >= 0.5:
        w, l, p_w = raw["image0_path"], raw["image1_path"], adjusted_p0
    else:
        w, l, p_w = raw["image1_path"], raw["image0_path"], 1.0 - adjusted_p0
    return PairRecord(str(raw["pair_id"]), raw["prompt"], w, l, weight, p_w, "calibrated_reward", {"reward_names": list(reward_names), "raw_scores_image0": s0_raw, "raw_scores_image1": s1_raw, "p_image0_mean": p0_mean, "p_image0_adjusted": adjusted_p0, "agreement": agreement, "confidence": confidence, "human_label_0": int(raw.get("label_0", -1))})
