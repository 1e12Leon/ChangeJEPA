"""Small CPU checks that need neither external trajectories nor checkpoints."""

import math
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from changejepa.data import Trajectories
from changejepa.model import Motion
from changejepa.planning import SCHEDULE, window_distance
from changejepa.protocol import starts
from changejepa.rgb import DIMS, STRIDE, measure
from changejepa.splits import RESERVED, evaluation_pairs, partitions
from prepare import build_cache


class DataTests(unittest.TestCase):
    def test_last_window_stays_in_episode(self):
        episodes = np.array([[0, 33], [33, 26]])
        rows = starts(episodes, [(1, 26), (0, 33)], 5)
        np.testing.assert_array_equal(rows, [0, 5, 7, 33])
        with self.assertRaises(ValueError):
            starts(episodes, [(0, 32)], 5)

    def test_held_out_episodes_are_excluded(self):
        episodes = np.array([[i * 201, 201] for i in range(10000)])
        groups = evaluation_pairs(episodes)
        self.assertEqual([len(group) for group in groups.values()], [50, 50, 50])
        held_out = set(RESERVED["cube"])
        for pairs in groups.values():
            for pair in pairs:
                self.assertLess(pair["start_step"] + 25, 201)
                self.assertEqual(pair["goal_row"] - pair["row"], 25)
                held_out.add(pair["episode_id"])
        for cfg in partitions("cube", episodes, groups):
            train, valid = set(dict(cfg["train"])), set(dict(cfg["validation"]))
            self.assertEqual((len(train), len(valid)), (7840, 980))
            self.assertEqual((cfg["windows"], cfg["validation_windows"]), (282240, 7840))
            self.assertFalse(train & valid)
            self.assertFalse((train | valid) & held_out)

    def test_cache_only_contains_training_transitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "frames.h5", Path(tmp) / "prior.npz"
            with h5py.File(source, "w") as f:
                pixels = f.create_dataset("pixels", (52, 224, 224, 3), dtype="uint8")
                pixels[:, 40, 35, 0] = 255
                f["action"] = np.ones((52, 2), np.float32)
                f["ep_len"] = [26, 26]
            with Trajectories(source) as ds:
                build_cache(
                    "tworoom", ds, [{"train": [[0, 26]]}], np.array([[0, 26], [26, 26]]), target
                )
            with np.load(target, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["coords"][0], [35, 40])
                np.testing.assert_array_equal(
                    np.flatnonzero(data["marked"]), [0, 5, 10, 15, 20, 25]
                )
                self.assertFalse(data["actions"][25:].any())


class PredictionTests(unittest.TestCase):
    def test_change_shapes(self):
        for task, dims in DIMS.items():
            with self.subTest(task=task):
                action_dim = 5 if task == "cube" else 2
                net = Motion(task, action_dim)
                for scale in (net.zs, net.ps, net.rs, net.ds, net.es):
                    scale.fill_(1)
                x = torch.zeros(1, dims)
                context = net.context(torch.zeros(1, 192), x, x)
                changes = net(
                    context, torch.zeros(1, 5, STRIDE * action_dim), torch.zeros(1, 5, 192)
                )
                self.assertEqual(changes.shape, (1, 5, dims))
                self.assertTrue(torch.isfinite(changes).all())

    def test_shortest_angle(self):
        net = Motion("reacher", 2)
        x = torch.tensor([math.pi - 0.1, -math.pi + 0.1])
        torch.testing.assert_close(net.diff(x, -x), torch.tensor([-0.2, 0.2]))

    def test_cube_cost_ignores_the_gripper(self):
        net = Motion("cube", 5)
        desired = torch.zeros(1, 1, 6)
        delta = torch.zeros(1, 1, 6)
        delta[:, :, 3:] = 10
        self.assertEqual(window_distance(net, delta, desired).item(), 0)
        delta[:, :, 0] = 10
        self.assertGreater(window_distance(net, delta, desired).item(), 0)

    def test_unobserved_geometry(self):
        blank = np.zeros((224, 224, 3), np.uint8)
        for task in DIMS:
            self.assertTrue(np.isnan(measure(task, blank)).all())

    def test_control_budget(self):
        self.assertEqual([blocks * STRIDE for _, blocks, _, _ in SCHEDULE], [25, 5, 5, 5, 5, 5])
