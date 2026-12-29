# ChangeJEPA environments

The experiments used separate environments for the change predictor, LeWM pretraining, and closed-loop evaluation. Run commands from the repository root. See the [main guide](../README.md) for the order of the training steps.

| Workload | Entry points | Runtime |
| --- | --- | --- |
| Data preparation and predictor training | `prepare.py`, `train.py` | Core |
| Prediction, planning, and model checks | `infer.py`, `verify.py` | Core |
| Encoder pretraining | `pretrain.py` | LeWM |
| TwoRoom, PushT, and Reacher evaluation | `evaluate.py` | Simulator with MuJoCo 2.3.7 |
| Cube evaluation | `evaluate.py` | Simulator with MuJoCo 3.3.7 |

## Core

Use Python 3.10 and the packages in [requirements.txt](../requirements.txt). The original GPU setup used PyTorch 2.2.1 with CUDA 12.1. For a GPU machine, install a compatible build of PyTorch 2.2.1 before installing the remaining packages.

```bash
conda create -n changejepa python=3.10 -y
conda activate changejepa
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests run on CPU using synthetic inputs. Offline prediction and planning also support `--device cpu`. A GPU is recommended for planning and full training. Checking the original archive with `python verify.py` alone uses only the standard library.

## Encoder pretraining

Create a separate environment for the [LeWorldModel](https://github.com/lucas-maes/le-wm) trainer. The reference system used Python 3.10.14 and a GPU with bfloat16 support.

```bash
conda create -n changejepa-lewm python=3.10 -y
conda activate changejepa-lewm
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  transformers==5.12.1 numpy==1.26.4 lightning==2.6.6 \
  stable-pretraining==0.1.8 stable-worldmodel==0.1.1 \
  hydra-core omegaconf einops wandb h5py hdf5plugin opencv-python-headless==4.9.0.80
```

[pretrain.py](../pretrain.py) reads a split created by `prepare.py --init` or supplied in a local archive. Use `--check` to read one sample and construct the network before starting the ten-epoch run. Online logging is disabled. The export keeps the vision encoder, projector, and action encoder, and maps the ViT parameter names to the format used by the core environment.

Switch back to `conda activate changejepa` before running `train.py`. Supply the pretraining output directory with `--pretrained`.

## Closed-loop evaluation

The evaluation script runs on `cuda:0`. It needs the original HDF5 file, a local model, and the task components from [Stable World Model](https://github.com/galilai-group/stable-worldmodel). The reference installation used the following versions in addition to the core dependencies.

| Component | Version |
| --- | --- |
| [stable-worldmodel](https://pypi.org/project/stable-worldmodel/0.1.1/) | 0.1.1 |
| torchvision | 0.17.1 |
| scikit-learn | 1.2.2 |
| Gymnasium | 1.2.2 |
| OmegaConf | Required |
| MuJoCo | 2.3.7 for TwoRoom, PushT, and Reacher, or 3.3.7 for Cube |

Keep Cube in a separate environment. The evaluator checks the MuJoCo version before running each task. The [evaluation configs](../lewm/config/eval) specify the environment names, reset functions, and goal setup. On a headless Linux system with EGL support, set `export MUJOCO_GL=egl` before launching the simulator.

## File locations

- The default data and checkpoint root is `weights/` inside the repository. The original offline bundle also supports `code/` and `weights/` as sibling directories. Use `--weights /path/to/weights` to select another root.
- [lewm/](../lewm) contains the required source files, configurations, and [MIT license](../lewm/LICENSE) from [LeWM revision 8edfeb3](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac). To use a compatible local checkout, set `CHANGEJEPA_LEWM` to the directory containing `module.py` and `config/`.
- Install the drivers and simulators separately. The Git repository excludes datasets, generated caches, and trained weights.
