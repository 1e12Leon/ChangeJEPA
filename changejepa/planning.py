"""Demonstration initialization, physical cost and receding-horizon CEM."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from changejepa.model import moments, visual
from changejepa.protocol import starts
from changejepa.rgb import STRIDE, measure

# (blocks planned, blocks executed, population, retained)
SCHEDULE = (
    (5, 5, 300, 30),
    (3, 1, 60, 6),
    (3, 1, 60, 6),
    (3, 1, 60, 6),
    (2, 1, 60, 6),
    (1, 1, 60, 6),
)


def retrieval(net, cfg, root):
    with np.load(Path(root) / cfg["task"] / "prior.npz", allow_pickle=False) as f:
        index = starts(f["episodes"], cfg["train"], 5)
        if len(index) != cfg["windows"]:
            raise ValueError("Wrong window count")
        q = f["coords"]
        x, y = q[index], q[index + 25]
        good = np.isfinite(x).all(1) & np.isfinite(y).all(1)
        a = f["actions"][index[good, None] + np.arange(25)]
        if len(a) != cfg["library_size"] or not np.isfinite(a).all():
            raise ValueError("Unexpected retrieval data")
        return Library(net, (x[good], y[good], a))


class Library(nn.Module):
    """One nearest neighbor in standardized start configuration and required motion."""

    def __init__(self, model, windows):
        super().__init__()
        x, y, a = [torch.as_tensor(t, device=model.pm.device, dtype=torch.float32) for t in windows]
        descriptor = self.describe(model, x, y)
        mu, sd = moments(descriptor)
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.register_buffer("keys", (descriptor - mu) / sd)
        self.register_buffer("values", ((a - model.am) / model.sd).reshape(len(a), 5, -1))
        assert torch.isfinite(self.keys).all() and len(a) > 0

    @staticmethod
    def describe(net, x, y):
        return torch.cat((net.describe(x), net.diff(y, x)), -1)

    def forward(self, net, x, y):
        key = self.describe(net, x, y)
        normalized = ((key - self.mu) / self.sd).nan_to_num()
        idx = torch.cdist(normalized, self.keys).argmin(1)
        return self.values[idx]


def window_distance(net, delta, goal):
    """Minimise the largest distance over three successive predicted times.

    Interpolate only in the observed change coordinates. Use the shorter arc
    for angular channels. No extra model or simulator queries.
    """
    before = torch.cat((torch.zeros_like(delta[:, :1]), delta[:, :-1]), 1)
    steps = torch.arange(1, STRIDE + 1, device=delta.device, dtype=delta.dtype) / STRIDE
    path = before[:, :, None] + net.diff(delta, before)[:, :, None] * steps[None, None, :, None]
    err = net.diff(path.flatten(1, 2), goal.nan_to_num()) * net.metric
    cost = (err * torch.isfinite(goal))[:, :, net.goal].square().sum(-1)
    return cost.unfold(1, 3, 1).amax(-1).amin(-1)


class GoalCost(nn.Module):
    horizon_cost = "terminal"

    def __init__(self, task, base, net, bank=None):
        super().__init__()
        self.task, self.base, self.net, self.action_bank = task, base, net, bank

    def prepare_visual_info(self, info):
        rgb = info["pixels"][:, -1].cpu().numpy().astype("uint8", copy=False)
        goal = info["goal"][:, -1].cpu().numpy().astype("uint8", copy=False)
        past = (
            info["rgb_history"][:, -2].cpu().numpy().astype("uint8", copy=False)
            if "rgb_history" in info
            else rgb
        )
        device = self.net.pm.device

        def obs(batch):
            return torch.as_tensor(
                np.stack([measure(self.task, r) for r in batch]), device=device, dtype=torch.float32
            )

        x, y = obs(rgb), obs(goal)
        p = obs(past) if past is not rgb else x
        z = torch.as_tensor(visual(self.base, rgb, device), dtype=torch.float32, device=device)
        out = {"context": self.net.context(z, p, x), "goal_delta": self.net.diff(y, x)}
        if self.action_bank is not None:
            out["initial_actions"] = self.action_bank(self.net, x, y)
        return out

    def get_cost(self, info, candidates):
        n, k = candidates.shape[:2]
        controls = candidates.flatten(0, 1).unflatten(-1, (STRIDE, -1))
        native = (controls * self.net.sd + self.net.am).clamp(-1, 1)
        blocks = ((native - self.net.am) / self.net.sd).flatten(-2)
        z = self.base.action_encoder(blocks)
        prediction = self.net(info["context"].flatten(0, 1), blocks, z)
        required = info["goal_delta"].flatten(0, 1)[:, None]
        if self.horizon_cost == "window":
            return window_distance(self.net, prediction, required).reshape(n, k)
        error = self.net.diff(prediction, required.nan_to_num()) * self.net.metric
        err = error * torch.isfinite(required)
        distance = err[:, :, self.net.goal].square().sum(-1)
        if self.horizon_cost == "terminal":
            return distance[:, -1].reshape(n, k)
        raise ValueError(self.horizon_cost)


class Planner:
    """One instance per episode or synchronized cohort. Generator persists across corrections."""

    def __init__(self, base, net, cfg, root, seed=42):
        self.device = net.am.device
        self.cfg = cfg
        self.library = retrieval(net, cfg, root)
        self.cost = GoalCost(cfg["task"], base, net, self.library).eval()
        self.iterations = 30 if cfg["task"] == "pusht" else 10
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.round = 0

    @torch.no_grad()
    def solve(self, info):
        """Return the full selected plan in standardized, five-action blocks."""
        if self.round >= len(SCHEDULE):
            raise ValueError("The 50-step control budget has been exhausted")
        h, _k, n, keep = SCHEDULE[self.round]
        first = self.round == 0
        self.cost.action_bank = self.library if first else None
        self.cost.horizon_cost = "terminal" if first else "window"
        obs = self.cost.prepare_visual_info(info)
        count = len(obs["context"])
        width = STRIDE * self.cost.net.act_dim
        initial = (
            obs.pop("initial_actions")
            if first
            else torch.zeros(count, h, width, device=self.device)
        )
        results = []
        # One environment per CEM batch, matching the archived generator stream.
        for i in range(count):
            context = {key: v[i : i + 1, None].expand(1, n, *v.shape[1:]) for key, v in obs.items()}
            mu = initial[i : i + 1]
            sd = torch.full_like(mu, 0.5 if first else 1.0)
            best_plan = mu
            best_cost = mu.new_full((1,), float("inf"))
            for _ in range(self.iterations):
                candidates = torch.randn(
                    1, n, h, width, generator=self.generator, device=self.device
                )
                candidates = candidates * sd[:, None] + mu[:, None]
                candidates[:, 0] = mu
                scores = self.cost.get_cost(context, candidates)
                values, indices = scores.topk(k=keep, dim=1, largest=False)
                elite = candidates[torch.zeros_like(indices), indices]
                mu = elite.mean(1)
                sd = elite.std(1)
                if not first:
                    best_plan = torch.where(
                        (values[:, 0] < best_cost)[:, None, None], elite[:, 0], best_plan
                    )
                    best_cost = torch.minimum(best_cost, values[:, 0])
            results.append(mu if first else best_plan)
        self.round += 1
        return torch.cat(results).cpu()

    def plan(self, rgb, goal, previous=None):
        """Execute the returned native controls, then supply a new observation unless done."""
        if self.round and previous is None:
            raise ValueError("For a correction, pass the observation from five steps earlier")
        info = {
            "pixels": torch.as_tensor(rgb[None, None]),
            "goal": torch.as_tensor(goal[None, None]),
        }
        if previous is not None:
            info["rgb_history"] = torch.as_tensor(np.stack([previous, rgb])[None])
        selected = self.solve(info)
        execute = SCHEDULE[self.round - 1][1]
        acts = selected[0, :execute].reshape(-1, self.cost.net.act_dim).numpy().copy()
        acts *= np.asarray(self.cfg["scaler"]["std"], dtype=np.float64)
        acts += np.asarray(self.cfg["scaler"]["mean"], dtype=np.float64)
        return acts
