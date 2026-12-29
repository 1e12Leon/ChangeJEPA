"""Train the ChangeJEPA predictor on the full registered training split."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from changejepa.data import Trajectories, write_json
from changejepa.model import BATCH, EPOCHS, Encoders, Motion, settings, sha256, visual
from changejepa.protocol import starts
from changejepa.rgb import measure


def row_batch(field, rows):
    # Read the same bounded spans as the original independent frame cache.
    frames = np.empty((len(rows), 224, 224, 3), np.uint8)
    i = 0
    while i < len(rows):
        end = rows.searchsorted(rows[i] + 480)
        frames[i:end] = field[rows[i] : rows[end - 1] + 1][rows[i:end] - rows[i]]
        i = end
    return frames


@torch.no_grad()
def inputs(ds, cfg, base, device, root, check=False):
    """No future visual features enter the network or the target."""
    task = cfg["task"]
    episodes = np.asarray([(e.start, e.length) for e in ds.episodes], np.int64)
    train, valid = cfg["train"], cfg["validation"]
    if set(dict(train)) & set(dict(valid)):
        raise ValueError("Training and validation episodes overlap")
    if check:
        train, valid = train[:4], valid[:2]
    with np.load(Path(root) / task / "prior.npz", allow_pickle=False) as bank:
        if not np.array_equal(episodes, bank["episodes"]):
            raise ValueError("Dataset episode offsets or lengths differ from the registered data")
        q = bank["coords"]
        marked = bank["marked"]
        act = bank["actions"]
    # Training labels and native actions in the compact prior come from the
    # original training RGB and actions. Recompute validation labels from RGB.
    frames = ds.field("rgb")
    controls = ds.field("action")
    if frames.shape[1:] != (224, 224, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected 224x224x3 uint8 HDF5 observations")
    for ep, n in valid:
        i = episodes[ep, 0]
        marked[i : i + n] = False
        act[i : i + n - 1] = controls[i : i + n - 1]
        offsets = list(range(0, n, 5))
        if offsets[-1] != n - 1:
            offsets.extend(range(n - 26, n, 5))
        ids = i + np.unique(offsets)
        for j in range(0, len(ids), 192):
            idx = ids[j : j + 192]
            rgb = row_batch(frames, idx)
            q[idx] = np.stack([measure(task, im) for im in rgb])
            marked[idx] = True
    dense = starts(episodes, train, 5)
    val = starts(episodes, valid, 25)
    if not check and (len(dense), len(val)) != (cfg["windows"], cfg["validation_windows"]):
        raise ValueError("Window count mismatch")
    origin = np.r_[dense, val]
    indices = origin[:, None] + np.arange(0, 26, 5)
    ep = np.searchsorted(episodes[:, 0], origin, side="right") - 1
    begin, size = episodes[ep].T
    if not marked[indices].all() or (origin + 25 >= begin + size).any():
        raise ValueError("An observation window is incomplete or crosses a reset")
    previous = np.maximum(begin, origin - 5)
    previous = np.where(marked[previous], previous, origin)
    # Check a subset against the HDF5 content before encoding the whole split.
    for i in dense[np.linspace(0, len(dense) - 1, 8, dtype=int)]:
        np.testing.assert_array_equal(controls[i : i + 25].astype("float32"), act[i : i + 25])
        np.testing.assert_allclose(q[i], measure(task, frames[i]), atol=1e-4, equal_nan=True)
    # Frame lookup order is preserved because FP16 encoding can depend on batch shape.
    coarse = np.r_[starts(episodes, train, 25), val]
    additional = np.setdiff1d(dense, coarse)
    future = np.unique((coarse[:, None] + np.arange(5, 26, 5)).ravel())
    if not np.isin(additional, future).all():
        raise ValueError("Missing dense start")
    z = np.full((len(origin), 192), np.nan, dtype=np.float32)
    for pool, needed in ((np.unique(coarse), coarse), (future, additional)):
        ids = np.unique(needed)
        positions = np.argsort(origin)
        target = positions[np.searchsorted(origin[positions], ids)]
        if not np.array_equal(origin[target], ids):
            raise ValueError("Unexpected lookup")
        for i in range(0, len(pool), 192):
            rows = pool[i : i + 192]
            left, right = ids.searchsorted([rows[0], rows[-1] + 1])
            if right <= left:
                continue
            values = visual(base, row_batch(frames, rows), device)
            z[target[left:right]] = values[rows.searchsorted(ids[left:right])]
            if i % (192 * 120) == 0:
                print("Encoded start frames", i, len(pool), flush=True)
    if not np.isfinite(z).all():
        raise ValueError("Missing or non-finite RGB embeddings")

    def cast(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    z, p, x, y, raw = map(
        cast, (z, q[previous], q[origin], q[indices[:, 1:]], act[origin[:, None] + np.arange(25)])
    )
    scale = cfg["scaler"]
    u = ((raw - cast(scale["mean"])) / cast(scale["std"])).reshape(len(raw), 5, -1)
    e = torch.cat([base.action_encoder(v) for v in u.split(1024)])
    if not e.isfinite().all():
        raise ValueError("Non-finite action embeddings")
    return (z, p, x, y, u, e, raw), len(dense)


def loss(net, example, training):
    z, p, x, y, ctrl, emb = example
    if training:
        p = torch.where(torch.rand_like(p[:, :1]) < 0.5, x, p)
    pred = net(net.context(z, p, x), ctrl, emb)
    mask = torch.isfinite(x[:, None]) & torch.isfinite(y)
    target = net.diff(y.nan_to_num(), x.nan_to_num()[:, None])
    if not training:
        mask[:, :-1] = False
    diff = net.diff(pred, target) / net.ds
    error = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.2, reduction="none")
    return (error * mask).sum() / mask.sum().clamp_min(1)


def train(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    folder, cfg = settings(args.weights, args.task, args.split)
    path = folder / "encoders.pt"
    if args.pretrained:
        path = args.pretrained / "encoders.pt"
        pre = json.loads((args.pretrained / "training.json").read_text())
        if (pre["task"], pre["seed"], pre["weights_sha256"]) != (
            args.task,
            cfg["partition"],
            sha256(path),
        ):
            raise ValueError("The new pretraining result is incompatible with this split")
        cfg["scaler"] = pre["action_scaler"]
    elif not path.is_file() or "scaler" not in cfg:
        raise FileNotFoundError("Run pretrain.py first and pass its output to --pretrained.")
    if not args.check:
        if not args.output:
            raise ValueError("Set --output to a fresh directory")
        args.output.mkdir(parents=True, exist_ok=False)
    base = Encoders(cfg, path).to(args.device)
    with Trajectories(args.dataset) as ds:
        batch, n = inputs(ds, cfg, base, args.device, args.weights, args.check)
    z, p, x, y, u, e, raw = batch
    rng = cfg["fits"][args.fit]["rng"]
    torch.manual_seed(rng)
    net = Motion(args.task, raw.shape[-1]).to(args.device)
    net.set_stats(tuple(v[:n] for v in (z, p, x, y, raw)), cfg["scaler"], e[:n])
    training = tuple(v[:n] for v in (z, p, x, y, u, e))
    validation = tuple(v[n:] for v in (z, x, x, y, u, e))
    if args.check:
        # Read an actual small sample and exercise both loss paths without updating any weights.
        with torch.no_grad():
            errors = [float(loss(net, training, True)), float(loss(net, validation, False))]
        if not np.isfinite(errors).all():
            raise ValueError(errors)
        print("Data, frozen encoders and loss paths OK", args.task, n, len(z) - n)
        return
    if args.pretrained:
        shutil.copyfile(path, args.output / "encoders.pt")
    torch.save({k: v.detach().cpu() for k, v in net.named_buffers()}, args.output / "statistics.pt")
    dest = args.output / f"motion_{args.fit}.pt"
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.00006)
    torch.set_float32_matmul_precision("high")
    best = float("inf")
    history = []
    run = {
        "task": args.task,
        "split": args.split,
        "fit": args.fit,
        "rng": rng,
        "scaler": cfg["scaler"],
        "encoders_sha256": sha256(path),
        "history": history,
    }
    for epoch in range(1, EPOCHS + 1):
        net.train()
        losses = []
        order = torch.randperm(n, device=args.device)
        for idx in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            error = loss(net, tuple(v[idx] for v in training), True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            losses.append(error.detach())
        scheduler.step()
        net.eval()
        with torch.no_grad():
            val = float(loss(net, validation, False))
            avg = float(torch.stack(losses).mean())
        if not np.isfinite([avg, val]).all():
            raise ValueError(f"Nonfinite loss at epoch {epoch}")
        if val < best:
            best = val
            tmp = dest.with_suffix(".tmp")
            torch.save({k: v.detach().cpu() for k, v in net.named_parameters()}, tmp)
            tmp.replace(dest)
            run.update(epoch=epoch, loss=val, sha256=sha256(dest))
        history.append([avg, val, len(losses)])
        write_json(args.output / "run.json", run)
        print(epoch, avg, val, flush=True)
