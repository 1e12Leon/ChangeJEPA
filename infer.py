"""Predicted physical changes or an initial action plan from RGB."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from changejepa.model import load, predict
from changejepa.paths import WEIGHTS
from changejepa.planning import Planner
from changejepa.rgb import DIMS


def read_rgb(path):
    with Image.open(path) as image:
        if image.size != (224, 224):
            raise ValueError("Use an original 224 x 224 observation")
        return np.array(image.convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("predict", "plan"))
    parser.add_argument("--task", choices=DIMS, required=True)
    parser.add_argument("--split", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--fit", choices=("a", "b"), default="a")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument(
        "--run", type=Path, help="Output folder of a new change-predictor training run"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rgb", type=Path)
    parser.add_argument("--goal", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument(
        "--actions", type=Path, help="NumPy array of 5 to 25 actions in native units"
    )
    parser.add_argument("--output", type=Path, help="Optional .npy path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if args.rgb is None:
        if args.goal or args.actions or args.previous:
            parser.error(
                "Set --rgb for custom inputs or use the built-in example without input paths"
            )
        example = args.weights / args.task / "example.npz"
        if not example.is_file():
            parser.error(f"Missing {example}. Run prepare.py --init or specify --weights.")
        with np.load(example, allow_pickle=False) as sample:
            rgb, goal, actions = sample["start"], sample["goal"], sample["actions"]
    else:
        if args.operation == "predict" and (not args.actions or args.goal):
            parser.error("predict uses --rgb and --actions")
        if args.operation == "plan" and (not args.goal or args.actions):
            parser.error("plan uses --rgb and --goal")
        rgb = read_rgb(args.rgb)
        goal = read_rgb(args.goal) if args.goal else None
        actions = np.load(args.actions, allow_pickle=False) if args.actions else None
    previous = read_rgb(args.previous) if args.previous else None
    base, net, cfg = load(
        args.task, args.split, args.fit, root=args.weights, device=args.device, run=args.run
    )
    if args.operation == "predict":
        result = predict(base, net, args.task, rgb, actions, previous)
    else:
        planner = Planner(base, net, cfg, args.weights, args.seed)
        result = planner.plan(rgb, goal, previous)
    if args.output:
        with args.output.open("xb") as stream:
            np.save(stream, result, allow_pickle=False)
    print(json.dumps(result.tolist(), allow_nan=False))


if __name__ == "__main__":
    main()
