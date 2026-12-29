"""Frozen visual and action encoders and the cumulative change predictor."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import ViTConfig, ViTModel

from changejepa.paths import LEWM, WEIGHTS
from changejepa.rgb import DIMS, GOAL, PERIODIC, STRIDE

IMAGE_SIZE, FEATURE_DIM, ACTION_BLOCK = 224, 192, STRIDE
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def tensors(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def settings(root, task, split):
    folder = Path(root) / task / f"split{split}"
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(
            f"No split configuration in {folder}. Run prepare.py --init or set --weights."
        )
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["task"] != task or split not in (1, 2, 3):
        raise ValueError("Wrong task or split")
    return folder, cfg


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_original_module(repo: Path):
    path = repo / "module.py"
    spec = importlib.util.spec_from_file_location("original_lewm_modules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Encoders(nn.Module):
    def __init__(self, cfg, path):
        super().__init__()
        self._build(LEWM, cfg["encoder"], len(cfg["scaler"]["mean"]))
        self.load_state_dict(tensors(path), strict=True)
        self.requires_grad_(False).eval()

    def _build(self, lewm, official, action_dim):
        cfg = official["encoder"]
        if (cfg["size"], cfg["patch_size"], cfg["image_size"], cfg["use_mask_token"]) != (
            "tiny",
            14,
            224,
            False,
        ):
            raise ValueError("Expected the released 224 px ViT-Tiny encoder with 14 px patches")
        self.patch_size = cfg["patch_size"]
        # Parameters of stable_pretraining.vit_hf for the released tiny config.
        self.encoder = ViTModel(
            ViTConfig(
                image_size=IMAGE_SIZE,
                patch_size=self.patch_size,
                hidden_size=FEATURE_DIM,
                num_hidden_layers=12,
                num_attention_heads=3,
                intermediate_size=768,
            ),
            add_pooling_layer=False,
            use_mask_token=False,
        )
        module = _load_original_module(lewm)
        act = {k: v for k, v in official["action_encoder"].items() if not k.startswith("_")}
        if act["input_dim"] != action_dim * ACTION_BLOCK:
            raise ValueError("LeWM action embedding must accept five ordered native controls")
        self.action_encoder = module.Embedder(**act)
        proj = {k: official["projector"][k] for k in ("input_dim", "hidden_dim", "output_dim")}
        self.projector = module.MLP(**proj, norm_fn=nn.BatchNorm1d)

    @torch.no_grad()
    def image_tokens(self, frames: torch.Tensor) -> torch.Tensor:
        pixels = frames.permute(0, 3, 1, 2).float() / 255
        mean = pixels.new_tensor(MEAN).view(1, 3, 1, 1)
        std = pixels.new_tensor(STD).view(1, 3, 1, 1)
        return self.encoder((pixels - mean) / std, interpolate_pos_encoding=True).last_hidden_state


EPOCHS = 40
BATCH = 512
WIDTH = 192
# Ordered 2-D observations, for relative coordinates when two regions are visible.
REGIONS = {"tworoom": (0,), "reacher": (), "pusht": (0, 2), "cube": (0, 3)}
# Per-unit conversions for measuring all terminal errors in common units.
# 25 pixels corresponds to the apparent radius of the T block. Cube scale is log size.
METRIC = {
    "tworoom": (1.0, 1.0),
    "reacher": (1.0, 1.0),
    "pusht": (1.0, 1.0, 1.0, 1.0, 25.0),
    "cube": (1.0, 1.0, 16.0, 1.0, 1.0, 16.0),
}


def moments(x):
    ok = torch.isfinite(x)
    m = x.nan_to_num().sum(0) / ok.sum(0).clamp_min(1)
    var = (x - m).nan_to_num().square().sum(0) / ok.sum(0).clamp_min(1)
    return m, var.sqrt().clamp_min(0.001)


class Motion(nn.Module):
    def __init__(self, task, action_dim):
        super().__init__()
        d = DIMS[task]
        self.offsets = REGIONS[task]
        self.nrel = 2 if len(self.offsets) > 1 else 0
        self.units = d
        self.act_dim = action_dim
        self.period = PERIODIC[task]
        self.goal = GOAL[task]
        for name, n in [
            ("zm", 192),
            ("zs", 192),
            ("am", action_dim),
            ("sd", action_dim),
            ("pm", d),
            ("ps", d),
            ("ds", d),
            ("rm", self.nrel),
            ("rs", self.nrel),
            ("em", 192),
            ("es", 192),
        ]:
            self.register_buffer(name, torch.zeros(n))
        self.register_buffer("angular", torch.tensor([i in self.period for i in range(d)]))
        self.register_buffer("metric", torch.tensor(METRIC[task]))
        self.visual = nn.Sequential(nn.Linear(192, 32), nn.SiLU(), nn.Linear(32, 12))
        self.action = nn.Sequential(nn.Linear(192, 24), nn.SiLU(), nn.Linear(24, 8))
        # Continuous normalized position, trigonometric coordinates, relative
        # offsets, previous displacement, visibility, control and recurrent memory.
        width = 6 * d + self.nrel + 12 + 8 + STRIDE * action_dim + action_dim + 32
        self.transition = nn.Sequential(
            nn.Linear(width, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, 128),
            nn.SiLU(),
            nn.Linear(128, d + 32),
        )
        self.linear = nn.Linear(STRIDE * action_dim, d, bias=False)
        nn.init.zeros_(self.linear.weight)

    def diff(self, x, y):
        z = x - y
        return torch.where(self.angular, torch.remainder(z + math.pi, 2 * math.pi) - math.pi, z)

    def rel(self, p):
        if not self.nrel:
            return p[..., :0]
        a, b = self.offsets
        return p[..., a : a + 2] - p[..., b : b + 2]

    def describe(self, p):
        # Periodic entries are encoded using unit vectors.
        raw = (p - self.pm) / self.ps
        ang = torch.where(self.angular, p, 0.0)
        centered = torch.where(self.angular, 0.0, raw)
        relative = (self.rel(p) - self.rm) / self.rs
        return torch.cat((centered, ang.cos() * self.angular, ang.sin(), relative), -1)

    @torch.no_grad()
    def set_stats(self, train, scaler, embed):
        z, _, x, y, _act = train
        self.am.copy_(torch.as_tensor(scaler["mean"]))
        self.sd.copy_(torch.as_tensor(scaler["std"]))
        for v, mu, sd in [
            (z, self.zm, self.zs),
            (x, self.pm, self.ps),
            (self.rel(x), self.rm, self.rs),
            (embed.flatten(0, 1), self.em, self.es),
        ]:
            m, s = moments(v)
            mu.copy_(m)
            sd.copy_(s)
        p = torch.cat([x[:, None], y], 1)
        dp = self.diff(p[:, 1:], p[:, :-1]).flatten(0, 1)
        self.ds.copy_(moments(dp)[1])
        assert (self.ds > 0.001).all()

    def context(self, z, previous, x):
        seen = torch.isfinite(x)
        x0 = torch.where(seen, x, self.pm)
        previous = torch.where(torch.isfinite(previous), previous, x0)
        v = self.diff(x0, previous) / self.ds
        image = self.visual(((z - self.zm) / self.zs).clamp(-6, 6))
        return torch.cat((x0, v, seen.float(), image), -1)

    def forward(self, c, control, embedding):
        d = self.units
        q, v, valid, vision = c.split([d, d, d, 12], -1)
        pos = q
        memory = q.new_zeros((len(q), 32))
        shifts = []
        action = self.action(((embedding - self.em) / self.es).clamp(-6, 6))
        vel = self.linear(control)
        avg = control.unflatten(-1, (STRIDE, -1)).mean(-2)
        for a, e, u, b in zip(control.unbind(1), action.unbind(1), avg.unbind(1), vel.unbind(1)):
            args = torch.cat(
                (
                    self.describe(pos),
                    v,
                    valid,
                    vision,
                    e,
                    a,
                    u,
                    memory,
                    self.diff(pos, q) / self.ds,
                ),
                dim=-1,
            )
            transition = self.transition(args)
            memory = transition[:, d:].tanh()
            v = transition[:, :d] + b
            pos = pos + v * self.ds
            shifts.append(self.diff(pos, q))
        return torch.stack(shifts, 1)


def encode_frames(base, frames, device):
    frames = torch.from_numpy(np.ascontiguousarray(frames))
    encoded = []
    for batch in frames.split(96):
        with torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=torch.device(device).type == "cuda"
        ):
            value = base.projector(base.image_tokens(batch.to(device))[:, 0])
        encoded.append(value.float().cpu().numpy())
    return np.concatenate(encoded)


@torch.no_grad()
def visual(model, rgb, device):
    z = encode_frames(model, rgb, device)
    bad = ~np.isfinite(z).all(axis=1)
    if bad.any():
        print("Re-encode in FP32:", int(bad.sum()), "of", len(z), flush=True)
        frames = torch.from_numpy(rgb[bad])
        z[bad] = np.concatenate(
            [
                model.projector(model.image_tokens(b.to(device))[:, 0]).cpu().numpy()
                for b in frames.split(32)
            ]
        )
    if not np.isfinite(z).all():
        raise ValueError("Encoder did not produce finite features in float32")
    return z


def load(task, split=1, fit="a", *, root=WEIGHTS, device="cpu", run=None):
    """Set run to the output of train.py to use newly trained parameters."""
    torch.set_float32_matmul_precision("highest")
    folder, cfg = settings(root, task, split)
    target = Path(run) if run is not None else folder
    weights = target / f"motion_{fit}.pt"
    if run is not None:
        meta = json.loads((target / "run.json").read_text())
        if (meta["task"], meta["split"], meta["fit"]) != (task, split, fit):
            raise ValueError("Requested task, split or fit differs from training run")
        expected = meta["sha256"]
    else:
        if "sha256" not in cfg["fits"][fit]:
            raise ValueError("Pass --run with the predictor directory produced by train.py.")
        expected = cfg["fits"][fit]["sha256"]
    if sha256(weights) != expected:
        raise ValueError("Unexpected predictor checksum")
    encoder_path = folder / "encoders.pt"
    if run is not None and (target / "encoders.pt").is_file():
        encoder_path = target / "encoders.pt"
        cfg["scaler"] = meta["scaler"]
    if run is not None and sha256(encoder_path) != meta["encoders_sha256"]:
        raise ValueError("Encoder differs from training run")
    base = Encoders(cfg, encoder_path).to(device)
    net = Motion(task, len(cfg["scaler"]["mean"]))
    states = tensors(weights)
    buffers = tensors(target / "statistics.pt")
    if (
        states.keys() != dict(net.named_parameters()).keys()
        or buffers.keys() != dict(net.named_buffers()).keys()
    ):
        raise ValueError("Incomplete or unexpected parameter set")
    net.load_state_dict(buffers | states, strict=True)
    net.requires_grad_(False).eval().to(device)
    return base, net, cfg


@torch.no_grad()
def predict(base, net, task, rgb, actions, previous=None):
    """Predict cumulative changes at native steps 5, 10, ... from one RGB frame."""
    from changejepa.rgb import measure

    device = net.am.device
    x = torch.as_tensor(measure(task, rgb), dtype=torch.float32, device=device)[None]
    p = (
        x
        if previous is None
        else torch.as_tensor(measure(task, previous), dtype=torch.float32, device=device)[None]
    )
    a = torch.as_tensor(actions, dtype=torch.float32, device=device)
    if (
        a.ndim != 2
        or a.shape[1] != net.act_dim
        or len(a) not in (5, 10, 15, 20, 25)
        or not a.isfinite().all()
    ):
        raise ValueError("Pass 5, 10, 15, 20 or 25 native actions with the correct task dimension")
    u = ((a - net.am) / net.sd).reshape(1, len(a) // STRIDE, -1)
    z = base.projector(base.image_tokens(torch.as_tensor(rgb[None], device=device))[:, 0])
    return net(net.context(z, p, x), u, base.action_encoder(u))[0].cpu().numpy()
