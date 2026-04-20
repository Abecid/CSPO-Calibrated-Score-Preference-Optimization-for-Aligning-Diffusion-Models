# CSPO: Calibrated Score Preference Optimization for Aligning Diffusion Models

`CSPO` is a calibrated reward-derived supervision method.

## Method

Baseline:

```text
Pick-a-Pic human label -> hard winner/loser -> DSPO-style loss, weight = 1
```

`cspo`:

```text
same image pair
-> score both images with black-box reward models
-> normalize/calibrate reward gaps
-> aggregate reward-model preference probabilities
-> orient pair by calibrated reward preference
-> weight DSPO loss by confidence and reward-model agreement
```

This attacks three concrete weaknesses of hard-pair DSPO/ABC-style tuning:

1. raw reward scales are not comparable;
2. low-margin or conflicting pairs should not get full gradient weight;
3. multiple reward models can disagree, and that disagreement is signal about label uncertainty.

## Fresh-machine setup

```bash
bash setup_env.sh
conda activate calib_dspo
bash smoke_test.sh
```

You need access to SD3.5:

```bash
huggingface-cli login
```

For W&B:

```bash
wandb login
```

## Edit config

Open `config.sh`. For a tiny smoke run, use:

```bash
TRAIN_REWARD_SPECS=""
HELDOUT_REWARD_SPECS=""
MAX_TRAIN_SAMPLES=8
MAX_TRAIN_STEPS=2
EVAL_EVERY_STEPS=0
```

For a first real run, defaults are closer:

```bash
MAX_TRAIN_SAMPLES=2000
TRAIN_REWARD_SPECS="pickscore,clipscore"
HELDOUT_REWARD_SPECS="clipscore"
MAX_TRAIN_STEPS=500
EVAL_EVERY_STEPS=100
```

## Data setup

```bash
bash data_setup.sh baseline calib_dspo
```

Optional ablations:

```bash
bash data_setup.sh baseline raw_margin calib_dspo calib_dspo_plus
```

`data_setup.sh` does all data prep. Do **not** manually run internal Python scripts unless debugging.

It will:

1. download/materialize Pick-a-Pic pairs;
2. filter ties like DSPO;
3. build baseline pairs from original human labels;
4. score the same pairs with reward models for `calib_dspo`;
5. build calibrated/confidence-weighted pair files;
6. prepare real in-domain and OOD eval prompt files from HF datasets.

Rerun `data_setup.sh` only if you change dataset, rewards, calibration, or pair construction. If you only change LR/steps/LoRA rank, rerun `train.sh` only.

## Train

```bash
bash train.sh baseline calib_dspo
```

The trainer logs to W&B:

- `train/loss`
- `train/implicit_acc`
- `train/model_mse`
- `train/ref_mse`
- `train/pair_weight_mean`
- `train/lr`
- every `EVAL_EVERY_STEPS`: held-out reward metrics on in-domain eval prompts

Final LoRA path:

```text
runs_sd35/train/<mode>/lora
```

## Eval

```bash
bash eval.sh baseline calib_dspo
```

This evaluates:

- in-domain prompts from Pick-a-Pic-style held-out split if available;
- OOD prompts from HPDv2 if available;
- held-out reward metrics from `HELDOUT_REWARD_SPECS`.

The script prints deltas versus baseline.

## Supported modes

- `baseline`: original Pick-a-Pic human label, hard pair, weight 1.
- `raw_margin`: reward-derived hard orientation with margin weighting, no disagreement penalty.
- `calib_dspo`: calibrated reward-derived orientation with confidence/agreement weighting.
- `calib_dspo_plus`: stricter Pareto-style agreement when using multiple rewards.

## What would count as a real win?

Not just training reward going up. The useful pattern is:

```text
same SD3.5 base
same Pick-a-Pic image pairs
same train steps
same LoRA config
baseline hard DSPO-style pairs vs calib_dspo calibrated reward-derived pairs
```

and `calib_dspo` improves:

- held-out reward;
- OOD prompt reward;
- training stability;
- without obvious collapse in qualitative samples.

If it only improves the reward used to build the pairs and hurts held-out eval, it is reward overfitting.

## Common issues

### SD3.5 permission error
Accept the Stability SD3.5 license on Hugging Face, then run `huggingface-cli login`.

### ImageReward missing
Either remove `imagereward` from reward specs or install:

```bash
pip install image-reward
```

### OOM
Try:

```bash
RESOLUTION=512
TRAIN_BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=8
EVAL_EVERY_STEPS=0
EVAL_NUM_PROMPTS=4
```
