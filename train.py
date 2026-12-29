"""Train the ChangeJEPA predictor on the full registered training split."""

import argparse
from pathlib import Path

from changejepa.paths import WEIGHTS
from changejepa.protocol import TASKS


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=TASKS, required=True)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--weights", type=Path, default=WEIGHTS)
    cli.add_argument("--split", type=int, choices=(1, 2, 3), default=1)
    cli.add_argument("--fit", choices=("a", "b"), default="a")
    cli.add_argument("--device", help="Defaults to CUDA if available, otherwise CPU")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--pretrained", type=Path, help="Optional fresh output of pretrain.py")
    cli.add_argument(
        "--check", action="store_true", help="Check a few episodes with no parameter updates"
    )
    args = cli.parse_args()

    import torch

    from changejepa.training import train

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    train(args)


if __name__ == "__main__":
    main()
