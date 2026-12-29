"""Closed-loop evaluation on the same held-out RGB pairs as the paper."""

import hashlib
import json
from dataclasses import replace

import cv2
import hdf5plugin  # noqa: F401  Register HDF5 compression filters.
import mujoco
import numpy as np
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler

from changejepa.model import load
from changejepa.paths import LEWM
from changejepa.planning import SCHEDULE, Planner

HISTORY_SIZE = 3


class VisionOnlyPolicy(swm.policy.WorldModelPolicy):
    def _prepare_info(self, info_dict):
        allowed = {
            key: info_dict[key]
            for key in ("pixels", "goal", "_needs_flush", "terminated")
            if key in info_dict
        }
        # The original get_cost pops this key before encoding the goal and
        # overwrites it with candidate actions before encoding the observation.
        allowed["action"] = np.zeros(
            (*allowed["pixels"].shape[:2], self.env.single_action_space.shape[-1]), dtype=np.float32
        )
        return super()._prepare_info(allowed)


class RGBHistory:
    """Cache causal RGB across native steps, padding at each environment reset."""

    def __init__(self, observation, stride, history_size=HISTORY_SIZE):
        self.offsets = np.arange(history_size - 1, -1, -1) * stride
        self.capacity = self.offsets[0] + 1
        self.frames = np.empty((self.capacity, *observation.shape), dtype=observation.dtype)
        self.age = np.full(len(observation), -1, dtype=np.int64)
        self.position = -1

    def append(self, observation, reset):
        self.position = (self.position + 1) % self.capacity
        self.frames[self.position] = observation
        self.age = np.minimum(self.age + 1, self.capacity - 1)
        self.age[reset] = 0

    def context(self):
        offsets = np.minimum(self.offsets[None], self.age[:, None])
        slots = (self.position - offsets) % self.capacity
        return self.frames[slots, np.arange(len(self.age))[:, None]]


class RGBHistoryPolicy(VisionOnlyPolicy):
    history_size = HISTORY_SIZE
    history_stride = None

    def set_env(self, env):
        super().set_env(env)
        self.rgb_history = None

    def _prepare_info(self, info_dict):
        current = np.asarray(info_dict["pixels"])[:, -1]
        if self.rgb_history is None:
            stride = self.cfg.action_block if self.history_stride is None else self.history_stride
            self.rgb_history = RGBHistory(current, stride, self.history_size)
        reset = np.asarray(
            info_dict.get("_needs_flush", np.zeros(len(current))), dtype=bool
        ).reshape(-1)
        done = np.asarray(info_dict.get("terminated", np.zeros(len(current))), dtype=bool).reshape(
            -1
        )
        self.rgb_history.append(current, reset)
        replanning = (~done) & (reset | np.array([not pending for pending in self._action_buffer]))
        prepared = super()._prepare_info(info_dict)
        if (self.rgb_history.age[replanning] > 0).any():
            prepared["rgb_history"] = torch.from_numpy(self.rgb_history.context())
        return prepared


class FeedbackPolicy(RGBHistoryPolicy):
    def set_env(self, env):
        super().set_env(env)
        self.at = 0
        self.next_query = 0

    def get_action(self, info_dict, **kwargs):
        if self.at == self.next_query and self.at < 50:
            h, k, _, _ = SCHEDULE[self.solver.planner.round]
            self.cfg = replace(self.cfg, horizon=h, receding_horizon=k)
            self.solver.configure(
                action_space=self.env.action_space, n_envs=self.env.num_envs, config=self.cfg
            )
            self.next_query += self.cfg.action_block * k
        self.at += 1
        return super().get_action(info_dict, **kwargs)


class Solver(swm.solver.CEMSolver):
    def __init__(self, planner):
        super().__init__(planner.cost, device=planner.device)
        self.planner = planner
        self.first = None

    def solve(self, info_dict, init_action=None):
        selected = self.planner.solve(info_dict)
        if self.first is None:
            self.first = hashlib.sha256(selected.contiguous().numpy().tobytes()).hexdigest()
        return {"actions": selected}


@torch.no_grad()
def evaluate(base, net, cfg, weights, dataset, cohort):
    t = cfg["task"]
    version = "3.3.7" if t == "cube" else "2.3.7"
    if mujoco.__version__ != version:
        raise RuntimeError(f"Use MuJoCo {version} for {t}")
    groups = json.loads((weights / t / "evaluation.json").read_text())
    rows = groups[str(cohort)]
    opts = OmegaConf.load(LEWM / "config" / "eval" / (t + ".yaml"))
    plan = OmegaConf.to_container(opts.plan_config, resolve=True) | {"warm_start": False}
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_ = [np.array(cfg["scaler"][v], np.float64) for v in ("mean", "std")]
    scaler.var_ = scaler.scale_**2
    scaler.n_features_in_, scaler.n_samples_seen_ = len(scaler.mean_), cfg["scaler"]["transitions"]
    solver = Solver(Planner(base, net, cfg, weights, cohort))
    policy = FeedbackPolicy(solver, swm.PlanConfig(**plan), process={"action": scaler})
    options = OmegaConf.to_container(opts.world, resolve=False)
    options.update(num_envs=len(rows), max_episode_steps=100, image_shape=(224, 224))
    world = swm.World(**options)
    try:
        world.set_policy(policy)
        report = world.evaluate(
            dataset=dataset,
            episodes_idx=[q["episode_id"] for q in rows],
            start_steps=[q["start_step"] for q in rows],
            goal_offset=25,
            eval_budget=50,
            callables=OmegaConf.to_container(opts.eval.callables, resolve=True),
        )
        flags = np.asarray(report["episode_successes"], bool).reshape(-1)
        if len(flags) != 50:
            raise RuntimeError("Unexpected number of evaluations")
        return "".join("1" if x else "0" for x in flags), solver.first
    finally:
        world.close()


def run(a):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    base, net, cfg = load(a.task, a.split, a.fit, root=a.weights, device="cuda:0", run=a.run)
    dataset = swm.data.HDF5Dataset(path=a.dataset.resolve())
    trials = {}
    for key in [a.cohort] if a.cohort else [42, 43, 44]:
        flags, first = evaluate(base, net, cfg, a.weights, dataset, key)
        trials[key] = {"flags": flags, "first_plan_sha256": first}
        if a.run is None:
            prior = cfg["fits"][a.fit]
            i = (key - 42) * 50
            trials[key]["matches_initial_plan"] = first == prior["first_plan"][key - 42]
            trials[key]["different_outcomes"] = sum(
                x != y for x, y in zip(flags, prior["flags"][i : i + 50])
            )
    allflags = "".join(t["flags"] for t in trials.values())
    result = {
        "task": a.task,
        "split": a.split,
        "fit": a.fit,
        "success": 100 * allflags.count("1") / len(allflags),
        "trials": trials,
    }
    if a.output:
        with a.output.open("x") as out:
            json.dump(result, out, indent=2)
    print(json.dumps(result))
