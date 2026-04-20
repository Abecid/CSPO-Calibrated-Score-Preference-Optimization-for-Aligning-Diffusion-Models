# Source notes and fidelity checks

This repo is a modular SD3.5 port of the DSPO training semantics plus calibrated reward-derived supervision.

## Upstream DSPO reference

Source: https://github.com/huaishengzhu/DSPO/tree/main

Key code path in `train.py` preserved here:

1. Pick-a-Pic-style data columns: `jpg_0`, `jpg_1`, `label_0`, `caption`.
2. Ties/no-decisions are filtered by keeping `label_0 in (0, 1)`.
3. Pair orientation: if `label_0 == 1`, `jpg_0` is preferred; if `label_0 == 0`, `jpg_1` is preferred.
4. Winner and loser use identical noise and timestep.
5. The trainable model is compared against a frozen reference model.
6. DSPO logit:

   ```text
   z = -0.5 * beta_dpo * ((L_model_w - L_model_l) - (L_ref_w - L_ref_l))
   ```

7. Upstream non-SDXL DSPO residual:

   ```text
   residual = model_diff_w - beta_dpo * (1 - sigmoid(z)) * (model_pred_w - ref_pred_w)
   loss = mean(residual^2)
   ```

In this repo, the baseline sets `preference_prob = 1`, so the residual scale is exactly `1 - sigmoid(z)`.

## SD3.5 adaptation

Upstream DSPO is implemented for SD1.5/SDXL UNet epsilon prediction. This repo adapts the same pairwise DSPO score-preference semantics to SD3.5 flow matching:

```text
target = noise - latent
noisy = sigma * noise + (1 - sigma) * latent
```

The SD3.5 model stack and transformer LoRA target modules follow the same SD3-family pattern used in NVIDIA FDFO's public code/model release.

## Calibrated supervision method

For `calib_dspo`, the same pair images are rescored with black-box rewards. Scores are normalized per reward model, converted into pairwise preference probabilities, and used to orient/weight the pair.

The DSPO objective is unchanged except that the hard target `1` becomes a soft target `preference_prob`:

```text
residual = model_diff_w - beta_dpo * (preference_prob - sigmoid(z)) * (model_pred_w - ref_pred_w)
```

For the baseline, `preference_prob = 1`, so this reduces to upstream DSPO's hard-label residual.

The confidence/reward-agreement weighting is inspired by recent preference tuning work on calibration, noisy labels, and conflicting rewards, especially CaPO-style reward calibration and ViPO/Semi-DPO-style conflict/noise handling.
