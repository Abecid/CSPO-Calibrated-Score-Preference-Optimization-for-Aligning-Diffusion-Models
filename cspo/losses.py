from __future__ import annotations
from typing import Dict
import torch


def dspo_score_loss(
    model_pred: torch.Tensor,
    ref_pred: torch.Tensor,
    target: torch.Tensor,
    pair_weight: torch.Tensor,
    beta_dpo: float,
    preference_prob: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """DSPO score-residual loss ported to SD3 flow matching.

    Upstream DSPO uses hard oriented pairs [winner; loser] and residual scale
    (1 - sigmoid(z)). This function keeps that exact baseline behavior when
    ``preference_prob`` is None or all ones. For calibrated reward-derived
    supervision, ``preference_prob`` is a soft target y in [0.5, 1.0], giving
    residual scale (y - sigmoid(z)).

    Batch layout is [winner; loser]. Winner/loser share noise and timestep.
    """
    model_diff_w, model_diff_l = (model_pred - target).chunk(2)
    ref_diff_w, ref_diff_l = (ref_pred - target).chunk(2)
    dims = tuple(range(1, model_diff_w.ndim))

    mlw = model_diff_w.pow(2).mean(dim=dims)
    mll = model_diff_l.pow(2).mean(dim=dims)
    rlw = ref_diff_w.pow(2).mean(dim=dims)
    rll = ref_diff_l.pow(2).mean(dim=dims)

    inside = -0.5 * beta_dpo * ((mlw - mll) - (rlw - rll))
    sig = torch.sigmoid(inside)

    if preference_prob is None:
        y = torch.ones_like(sig)
    else:
        y = preference_prob.to(device=sig.device, dtype=sig.dtype).clamp(0.5, 1.0)

    pred2_w = (model_pred - ref_pred).chunk(2)[0]
    residual = model_diff_w - beta_dpo * (y - sig)[:, None, None, None] * pred2_w
    per_pair = residual.pow(2).mean(dim=dims)

    w = pair_weight.to(per_pair.device, dtype=per_pair.dtype).clamp_min(1e-8)
    loss = (per_pair * w).sum() / w.sum()

    return {
        "loss": loss,
        "per_pair_loss": per_pair.detach(),
        "implicit_acc": (inside > 0).float().mean().detach(),
        "model_mse": (0.5 * (mlw.mean() + mll.mean())).detach(),
        "ref_mse": (0.5 * (rlw.mean() + rll.mean())).detach(),
        "inside_mean": inside.mean().detach(),
        "sigmoid_mean": sig.mean().detach(),
        "preference_prob_mean": y.mean().detach(),
    }
