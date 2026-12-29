"""Prepare the main experiments from LeWM HDF5 files or rebuild an existing RGB cache."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from changejepa.data import Trajectories, write_json
from changejepa.paths import WEIGHTS
from changejepa.protocol import starts
from changejepa.rgb import DIMS, measure
from changejepa.splits import SIZES, evaluation_pairs, partitions


def build_cache(task, ds, configs, episodes, output):
    """Measure each required frame once across the union of the three training splits."""
    usable = {}
    for cfg in configs:
        for ep, n in cfg["train"]:
            if usable.setdefault(ep, n) != n:
                raise ValueError("Inconsistent full-data split")
    coords = np.full((ds.rows, DIMS[task]), np.nan, np.float32)
    actions = np.zeros(ds.field("action").shape, np.float32)
    marked = np.zeros(ds.rows, bool)
    for count, (ep, n) in enumerate(sorted(usable.items())):
        start, size = episodes[ep]
        if size != n:
            raise ValueError("Dataset and split do not match")
        actions[start : start + n - 1] = ds.field("action")[start : start + n - 1]
        offsets = list(range(0, n, 5))
        if offsets[-1] != n - 1:
            offsets.extend(range(n - 26, n, 5))
        rgb = ds.field("rgb")[start : start + n]
        for j in sorted(set(offsets)):
            coords[start + j] = measure(task, rgb[j])
            marked[start + j] = True
        if count % 500 == 0:
            print(task, count, len(usable), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(
            stream, coords=coords, actions=actions, episodes=episodes, marked=marked
        )
    return np.isfinite(coords).all(axis=1)


def initialize(task, ds, episodes, root):
    """Write a task atomically so a failed conversion leaves no partial experiment."""
    dest = root / task
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Use --weights to choose a fresh root.")
    if (len(episodes), ds.rows) != SIZES[task]:
        raise ValueError(f"Expected the original {task} dataset (episodes, frames) = {SIZES[task]}")
    if ds.field("rgb").shape[1:] != (224, 224, 3) or ds.field("rgb").dtype != np.uint8:
        raise ValueError("Expected 224x224 RGB frames in uint8 format")
    if ds.field("action").shape[1:] != ((5,) if task == "cube" else (2,)):
        raise ValueError(f"Unexpected action dimensions for {task}")

    groups = evaluation_pairs(episodes)
    configs = partitions(task, episodes, groups)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / task
        visible = build_cache(task, ds, configs, episodes, staging / "prior.npz")
        for split, cfg in enumerate(configs, 1):
            idx = starts(episodes, cfg["train"], 5)
            cfg["library_size"] = int((visible[idx] & visible[idx + 25]).sum())
            if not cfg["library_size"]:
                raise ValueError("No training window has two fully visible endpoints")
            write_json(staging / f"split{split}" / "config.json", cfg)
        write_json(staging / "evaluation.json", groups)
        # A held-out example for infer.py, never included in training or retrieval.
        pair = groups["42"][0]
        start, stop = pair["row"], pair["goal_row"]
        np.savez_compressed(
            staging / "example.npz",
            start=ds.field("rgb")[start],
            goal=ds.field("rgb")[stop],
            actions=ds.field("action")[start:stop],
        )
        staging.rename(dest)
    print(f"Prepared {dest}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=DIMS, required=True)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--weights", type=Path, default=WEIGHTS, help="Root for task directories")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--init", action="store_true", help="Create splits, example and cache from HDF5"
    )
    mode.add_argument("--output", type=Path, help="Rebuild only a prior.npz from existing splits")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.output and args.output.exists():
        cli.error(f"Choose a new path for the cache: {args.output}")
    with Trajectories(args.dataset) as ds:
        episodes = np.asarray([(e.start, e.length) for e in ds.episodes], np.int64)
        if args.init:
            initialize(args.task, ds, episodes, args.weights)
        else:
            configs = [
                json.loads((args.weights / args.task / f"split{i}" / "config.json").read_text())
                for i in (1, 2, 3)
            ]
            build_cache(args.task, ds, configs, episodes, args.output)


if __name__ == "__main__":
    main()
