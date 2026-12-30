<div align="center">

# [ChangeJEPA: Learning and Planning in the Space of Changes](https://arxiv.org/abs/2612.32781)

**Liang Yao**<sup>1,2</sup> &nbsp; **Fan Liu**<sup>1,2,✉</sup> &nbsp; **Hongbo Lu**<sup>3,4</sup> &nbsp; **Xiang Gu**<sup>1</sup><br>
**Yijun Shen**<sup>5</sup> &nbsp; **Chuanyi Zhang**<sup>1</sup> &nbsp; **Pai Peng**<sup>4,✉</sup>

<sup>1</sup> Hohai University &nbsp; <sup>2</sup> Key Laboratory of Water Big Data Technology of the Ministry of Water Resources<br>
<sup>3</sup> Shanghai Jiao Tong University &nbsp; <sup>4</sup> COWARobot &nbsp; <sup>5</sup> East China Normal University

<sup>✉</sup> Corresponding authors

[**Project page**](https://changejepa.github.io/) &nbsp; · &nbsp; [**Paper**](https://arxiv.org/abs/2612.32781) &nbsp; · &nbsp; [**🤗 Models**](https://huggingface.co/1e12Leon/ChangeJEPA) &nbsp; · &nbsp; [**Datasets**](https://huggingface.co/collections/quentinll/lewm) &nbsp; · &nbsp; [**Results**](#results) &nbsp; · &nbsp; [**Getting started**](#getting-started) &nbsp; · &nbsp; [**Citation**](#citation)

</div>

## News

- **December 30, 2026** — All 24 predictors, their encoders and the planning examples are available on [Hugging Face](https://huggingface.co/1e12Leon/ChangeJEPA).
- **December 29, 2026** — We released the code for encoder pretraining, change prediction, planning, and closed-loop evaluation. Watch the [68-second method overview](https://changejepa.github.io/#watch) and [motion demos for all four tasks](https://changejepa.github.io/#demo).
- **December 20, 2026** — We posted [ChangeJEPA](https://arxiv.org/abs/2612.32781) on arXiv.

## Introduction

**ChangeJEPA** is a world model for visual goal-conditioned planning. Consider an agent moving through a doorway. The walls determine which actions will work, but the planner can score a route using just the agent's horizontal and vertical displacement. ChangeJEPA uses the whole image as context and predicts the motion that matters for the task.

![ChangeJEPA accumulates motion over action blocks. Training compares predictions with observed motion, and planning compares them with the change required to reach the goal.](assets/changejepa.png)

Given a current image and a sequence of actions, the model predicts cumulative changes every five steps. During training, a fixed measurement function extracts targets from RGB frames. At planning time, the same function measures the change needed to reach the goal image. The planner retrieves a similar training trajectory, refines its actions with the cross-entropy method (CEM), and uses new observations to correct the remaining error.

## Results

ChangeJEPA predicts two to six scalars per horizon and achieves **97.81% mean planning success** across four tasks.

| Success (%) | TwoRoom | PushT | Reacher | Cube | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| ChangeJEPA | 99.78 ± 0.34 | 96.89 ± 1.00 | 100.00 ± 0.00 | 94.56 ± 1.42 | **97.81 ± 0.29** |

Each task uses 150 held-out start–goal pairs and a budget of 50 actions per pair. We report the mean and sample standard deviation across six fits (three training splits and two predictor initializations per split). We average the four tasks within each fit before computing the final column.

### Which components improve planning?

The joint predictor learns both future features and geometric changes. With its weights fixed, measuring the remaining change from new images raises mean success from **90.72% to 97.97%**. ChangeJEPA learns geometric changes alone and reaches **97.81%**.

| Predictor | Plan score | How we update the remaining change | Mean success (%) |
| --- | --- | --- | ---: |
| LeWM (our reproduction) | Feature | — | 83.72 ± 1.84 |
| Joint | Feature | — | 89.83 ± 0.81 |
| Joint | Change | Subtract predicted motion | 90.72 ± 0.48 |
| Joint | Change | Measure from the latest image | 97.97 ± 0.50 |
| **ChangeJEPA** | Change | Measure from the latest image | **97.81 ± 0.29** |

### What should the model predict?

With the same retrieval procedure and search budget, predicting geometric changes improves mean success over feature residuals by **6.09 percentage points**. The largest gain is on PushT, where success rises from 72.22% to 96.89%.

| Prediction target | TwoRoom | PushT | Reacher | Cube | Mean success (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Future features | **100.00** | 46.56 | 99.78 | 94.89 | 85.31 ± 2.21 |
| Feature residuals | 99.44 | 72.22 | 99.33 | **95.89** | 91.72 ± 1.69 |
| Geometric changes | 99.78 | **96.89** | **100.00** | 94.56 | **97.81 ± 0.29** |

### How much training data is enough?

With **10% of the training data**, ChangeJEPA reaches **95.69%** mean success. Our LeWM reproduction reaches 83.72% with all the data. Both methods use the same subsets and test pairs. For ChangeJEPA, each subset limits encoder training, predictor fitting, and the retrieval library. Shaded bands show one standard deviation across fits.

[![Planning success at five training fractions. ChangeJEPA rises from 95.69% to 97.81% and LeWM from 62.50% to 83.72%.](assets/data-efficiency.svg)](https://changejepa.github.io/#efficiency)

### How quickly can the model plan?

ChangeJEPA produces its first plan **3.95× faster** on average. On NVIDIA L20 GPUs, we time image processing and the initial CEM search, excluding later corrections.

| Model | Total parameters | Predictor parameters | Time to first plan (ms) |
| --- | ---: | ---: | ---: |
| LeWM | 18.035 M | 11.584 M | 919.4 ± 128.6 |
| ChangeJEPA | **6.546 M** | **0.096 M** | **232.5 ± 32.2** |

[Explore the ablations](https://changejepa.github.io/#ablation) · [Compare efficiency by task](https://changejepa.github.io/#efficiency)

## Getting started

Clone the repository and install the core dependencies. The CPU tests use synthetic inputs and run without datasets, simulators, or checkpoints.

```bash
git clone https://github.com/1e12Leon/ChangeJEPA.git
cd ChangeJEPA
conda create -n changejepa python=3.10 -y
conda activate changejepa
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Pretrained models

Download the [ChangeJEPA checkpoints](https://huggingface.co/1e12Leon/ChangeJEPA) to run prediction and planning on CPU. Each task includes a held-out example, a retrieval cache, three encoder sets and six predictors. The examples run without a simulator or the full training datasets.

```bash
python -m pip install "huggingface_hub>=0.34,<1"
hf download 1e12Leon/ChangeJEPA --include "pusht/*" --local-dir weights
python infer.py predict --task pusht --device cpu
python infer.py plan --task pusht --device cpu
```

For another task, replace `pusht` in the download pattern and both commands with `tworoom`, `reacher` or `cube`. To verify all 24 predictors, download the full bundle into the same directory.

```bash
hf download 1e12Leon/ChangeJEPA --local-dir weights
python verify.py --weights weights --device cpu --plan
```

To train from scratch, start with [data preparation](#data-preparation) in a fresh workspace. The [environment guide](docs/environment.md) covers GPU setup, LeWM pretraining, and simulators.

## Data preparation

Download the original HDF5 trajectories for the task you want to run. Each task uses 224 × 224 RGB observations. Keep the original frame and episode order.

| Task | Dataset | HDF5 file | Action dimensions | Predicted changes per horizon |
| --- | --- | --- | ---: | --- |
| `tworoom` | [TwoRoom](https://huggingface.co/datasets/quentinll/lewm-tworooms) | `tworoom.h5` | 2 | Agent displacement (2) |
| `pusht` | [PushT](https://huggingface.co/datasets/quentinll/lewm-pusht) | `pusht_expert_train.h5` | 2 | Pusher displacement, block displacement, and block rotation (5) |
| `reacher` | [Reacher](https://huggingface.co/datasets/quentinll/lewm-reacher) | `reacher.h5` | 2 | Shoulder and elbow rotations (2) |
| `cube` | [Cube](https://huggingface.co/datasets/quentinll/lewm-cube) | `cube_single_expert.h5` | 5 | Displacement and log-scale change for the cube and gripper (6) |

For example, download [`pusht_expert_train.h5.zst`](https://huggingface.co/datasets/quentinll/lewm-pusht/tree/main) into `data/` and decompress it with `zstd`. For a `.tar.zst` archive, use `tar --zstd -xf`.

```bash
zstd -d data/pusht_expert_train.h5.zst
python prepare.py --init --task pusht --dataset data/pusht_expert_train.h5
```

This creates `weights/pusht/` with three split configurations, evaluation pairs, one example, and a cache of training actions and RGB measurements. The input HDF5 file stays unchanged. Use a fresh task directory and pass `--weights PATH` to all commands if you store it elsewhere. See [splits.py](changejepa/splits.py) for the episode selection rules.

## Training

### 1. Pretrain the encoders

Create the [LeWM environment](docs/environment.md#encoder-pretraining) first. Each split uses one set of encoders shared by fits `a` and `b`. The first command below checks the inputs and model. The second trains for ten epochs.

```bash
conda activate changejepa-lewm
python pretrain.py --task pusht --split 1 --dataset data/pusht_expert_train.h5 --check
python pretrain.py --task pusht --split 1 --dataset data/pusht_expert_train.h5 \
  --output runs/encoder-pusht-1
```

### 2. Train the change predictor

Return to the core environment. The model freezes the image encoder, projector, and action encoder. It learns from changes at steps 5, 10, 15, 20, and 25, and saves the predictor with the lowest validation loss at step 25.

```bash
conda activate changejepa
python train.py --task pusht --split 1 --fit a --dataset data/pusht_expert_train.h5 \
  --pretrained runs/encoder-pusht-1 --check
python train.py --task pusht --split 1 --fit a --dataset data/pusht_expert_train.h5 \
  --pretrained runs/encoder-pusht-1 --output runs/pusht-1a
```

Training runs for 40 epochs with a batch size of 512. Use a fresh output directory for each run. Repeat with `--fit b` for the second initialization or `--split 2` and `--split 3` for the other splits. Each split needs its own encoder.

## Inference and planning

Use the example created by `prepare.py` to predict motion or plan a route to the goal. Both operations work offline.

```bash
python infer.py predict --task pusht --run runs/pusht-1a --device cpu
python infer.py plan --task pusht --run runs/pusht-1a --output plan.npy
```

For PushT, `predict` returns a `(5, 5)` array for 25 actions. Each row gives the cumulative change from the starting frame in the order `[pusher_dx, pusher_dy, block_dx, block_dy, block_dtheta]`. Displacements are in pixels and rotations are in radians. The initial `plan` returns 25 native actions with shape `(25, 2)`. On Cube, the planner scores only the cube coordinates.

### Custom inputs

Use original 224 × 224 RGB images and a NumPy action array of shape `(T, action_dim)` in native units. `T` can be 5, 10, 15, 20, or 25. If available, pass the frame from five steps earlier with `--previous`.

```bash
python infer.py predict --task pusht --run runs/pusht-1a \
  --rgb current.png --actions actions.npy --output changes.npy
python infer.py plan --task pusht --run runs/pusht-1a \
  --rgb current.png --goal goal.png --output custom_plan.npy
```

### Python API

Load the predictor once and reuse it for both prediction and planning.

```python
import numpy as np

from changejepa.model import load, predict
from changejepa.paths import WEIGHTS
from changejepa.planning import Planner

base, net, cfg = load("pusht", run="runs/pusht-1a", device="cpu")
with np.load(WEIGHTS / "pusht" / "example.npz") as sample:
    start, goal, actions = sample["start"], sample["goal"], sample["actions"]

changes = predict(base, net, "pusht", start, actions)
planner = Planner(base, net, cfg, WEIGHTS)
commands = planner.plan(start, goal)
print(changes.shape, commands.shape)  # (5, 5) (25, 2)
```

For closed-loop control, keep one `Planner` per episode. After executing the initial commands, call `planner.plan(current, goal, previous)` with the latest RGB frame and the frame from five steps earlier.

### Using a local checkpoint bundle

If you have the original bundle, set `--weights` to the directory containing the task folders. Omit `--run` to use its saved predictors. The default selection is `--split 1 --fit a`.

```bash
python verify.py --weights /path/to/weights --task pusht --device cpu
python infer.py predict --weights /path/to/weights --task pusht
python infer.py plan --weights /path/to/weights --task pusht
```

## Evaluation

Set up the [simulator environment](docs/environment.md#closed-loop-evaluation) for your task. Run one cohort of 50 pairs with `--cohort 42`, or omit that option to evaluate all 150 pairs. Use the same `--split` and `--fit` as the training run.

```bash
python evaluate.py --task pusht --split 1 --fit a --run runs/pusht-1a \
  --dataset data/pusht_expert_train.h5 --output result.json
```

The [planner](changejepa/planning.py) executes up to 25 actions in the initial plan. It then makes at most five corrections, observing the scene again after every five actions. The evaluator records the success rate, per-episode outcomes, and a checksum of each cohort's first plan.

## Acknowledgments

We thank the [LeWorldModel](https://github.com/lucas-maes/le-wm) and [Stable World Model](https://github.com/galilai-group/stable-worldmodel) teams for the datasets, model components, and evaluation tools. The bundled [LeWM source](lewm) retains its [MIT license](lewm/LICENSE).

## Contact

For questions about the code or experiments, please [open an issue](https://github.com/1e12Leon/ChangeJEPA/issues). Fan Liu and Pai Peng are the corresponding authors.

## Citation

If you use ChangeJEPA in your research, please cite the paper.

```bibtex
@misc{yao2026changejepa,
  title         = {{ChangeJEPA}: Learning and Planning in the Space of Changes},
  author        = {Liang Yao and Fan Liu and Hongbo Lu and Xiang Gu and Yijun Shen and Chuanyi Zhang and Pai Peng},
  year          = {2026},
  eprint        = {2612.32781},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.32781}
}
```
