"""Check file integrity, the 24 archived predictors, five-step labels and retrieval state."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from changejepa.paths import WEIGHTS
from changejepa.protocol import TASKS


def verify(root, t, device=None, plan=False):
    content = json.loads((root / t / "checksums.json").read_text())
    for path, signature in content.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != signature:
            raise ValueError(f"Corrupted file {path}")
    rows = []
    if device:
        import cv2
        import numpy as np
        import torch

        from changejepa.model import load, predict
        from changejepa.planning import Planner
        from changejepa.rgb import measure

        cv2.setNumThreads(1)
        torch.set_num_threads(3)
        with np.load(root / t / "example.npz", allow_pickle=False) as raw:
            x, y, u = raw["start"], raw["goal"], raw["actions"]
    for split in range(1, 4):
        meta = json.loads((root / t / f"split{split}" / "config.json").read_text())
        assert meta["task"] == t
        assert not set(dict(meta["train"])).intersection(dict(meta["validation"]))
        for fit, record in meta["fits"].items():
            assert record["sha256"] == content[f"{t}/split{split}/motion_{fit}.pt"]
            assert len(record["flags"]) == 150 and record["flags"].count("1") == record["success"]
            rows.append(100 * record["success"] / 150)
            if not device:
                continue
            base, net, cfg = load(t, split, fit, root=root, device=device)
            assert sum(p.numel() for p in net.parameters()) == record["parameters"]
            pred = predict(base, net, t, x, u)
            np.testing.assert_allclose(pred, np.asarray(record["reference"]), atol=3e-3, rtol=2e-4)
            if fit == "a":
                planner = Planner(base, net, cfg, root)
                a, b = [
                    torch.tensor(measure(t, image)[None], dtype=torch.float32, device=device)
                    for image in (x, y)
                ]
                init = planner.library(net, a, b)[0].cpu().numpy()
                np.testing.assert_allclose(
                    init, np.asarray(meta["reference_initial"]), atol=1e-5, rtol=1e-5
                )
                if plan and split == 1:
                    for i, n in enumerate((25, 5, 5, 5, 5, 5)):
                        actions = planner.plan(x, y, None if i == 0 else x)
                        assert actions.shape == (n, net.act_dim) and np.isfinite(actions).all()
                del planner
            del base, net
    assert len(rows) == 6
    print(f"{t} verified. Archived success {mean(rows):.2f} +/- {stdev(rows):.2f}", flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--task", choices=TASKS)
    p.add_argument(
        "--device", help="cpu or cuda. Without this option only files and metadata are checked."
    )
    p.add_argument(
        "--plan", action="store_true", help="Also exercise the six planning calls on fixed inputs"
    )
    opts = p.parse_args()
    if opts.plan and not opts.device:
        p.error("--plan needs --device")
    tasks = [opts.task] if opts.task else TASKS
    if any(not (opts.weights / task / "checksums.json").is_file() for task in tasks):
        p.error(
            "This check needs the original archive. Set --weights or run the unit tests instead."
        )
    scores = [verify(opts.weights, t, opts.device, opts.plan) for t in tasks]
    if not opts.task:
        means = [mean(parts) for parts in zip(*scores)]
        print(f"Archived mean {mean(means):.2f} +/- {stdev(means):.2f}")
