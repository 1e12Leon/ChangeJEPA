"""Reconstruct the main experiment splits from the LeWM episode table."""

import numpy as np

from changejepa.protocol import starts

# Additional episodes held out of all three partitions, in the original HDF5 order.
# Reacher and Cube have identical episode boundaries.
# fmt: off
_FIXED_LENGTH = (
    69, 146, 396, 555, 683, 896, 1005, 1049, 1347, 1675,
    1842, 1935, 1988, 2312, 2426, 2633, 3161, 3560, 3625, 3706,
    4029, 4457, 4659, 4730, 5089, 5090, 5136, 5245, 5251, 5339,
    5568, 5753, 5838, 5994, 6019, 6057, 6078, 6720, 6739, 7134,
    7423, 7463, 7526, 7993, 8284, 8489, 8631, 8888, 8952, 9790,
)
RESERVED = {
    "cube": _FIXED_LENGTH,
    "reacher": _FIXED_LENGTH,
    "tworoom": (
        70, 149, 400, 559, 691, 908, 1017, 1061, 1352, 1682,
        1845, 1939, 1990, 2318, 2433, 2639, 3163, 3569, 3634, 3714,
        4033, 4464, 4666, 4737, 5097, 5098, 5143, 5251, 5256, 5344,
        5575, 5760, 5845, 5999, 6022, 6060, 6081, 6730, 6749, 7147,
        7436, 7477, 7542, 8005, 8296, 8501, 8649, 8904, 8970, 9791,
    ),
    "pusht": (
        143, 323, 805, 1048, 1323, 1700, 1979, 2056, 2750, 3223,
        3553, 3710, 3796, 4411, 4652, 4960, 5929, 6713, 6861, 6996,
        7591, 8414, 8839, 8939, 9788, 9789, 9875, 10094, 10104, 10209,
        10550, 10892, 11045, 11279, 11310, 11355, 11379, 12533, 12553, 13250,
        13720, 13859, 13971, 14743, 15479, 15879, 16076, 16430, 16585, 18153,
    ),
}
# fmt: on

# Episode and frame counts identify the four original releases.
SIZES = {
    "tworoom": (10000, 920809),
    "pusht": (18685, 2336736),
    "reacher": (10000, 2010000),
    "cube": (10000, 2010000),
}


def evaluation_pairs(episodes):
    """Sample three cohorts of 50 valid starts in native frame order."""
    counts = np.maximum(episodes[:, 1] - 25, 0)
    ends = counts.cumsum()
    groups = {}
    for seed in (42, 43, 44):
        # The original sampling range excludes the last candidate.
        draws = np.random.default_rng(seed).choice(int(ends[-1]) - 1, 50, replace=False)
        pairs = []
        for draw in sorted(draws):
            ep = int(ends.searchsorted(draw, side="right"))
            step = int(draw - (ends[ep] - counts[ep]))
            row = int(episodes[ep, 0]) + step
            pairs.append({"episode_id": ep, "start_step": step, "row": row, "goal_row": row + 25})
        groups[str(seed)] = pairs
    return groups


def partitions(task, episodes, groups):
    """Use the same ordered split for encoder pretraining and predictor fitting."""
    held_out = {r["episode_id"] for group in groups.values() for r in group}
    held_out.update(RESERVED[task])
    pool = sorted(set(range(len(episodes))) - held_out)

    def select(indices):
        # Filter short PushT episodes after shuffling to preserve the partition boundaries.
        minimum = 51 if task == "pusht" else 26
        return [[int(i), int(episodes[i, 1])] for i in indices if episodes[i, 1] >= minimum]

    configs = []
    for seed in (3072, 3073, 3074):
        order = np.random.default_rng(seed).permutation(pool)
        train = select(order[: len(pool) * 8 // 10])
        validation = select(order[len(pool) * 8 // 10 : len(pool) * 9 // 10])
        configs.append(
            {
                "task": task,
                "partition": seed,
                "encoder": {
                    "encoder": {
                        "size": "tiny",
                        "patch_size": 14,
                        "image_size": 224,
                        "use_mask_token": False,
                    },
                    "action_encoder": {"input_dim": 25 if task == "cube" else 10, "emb_dim": 192},
                    "projector": {"input_dim": 192, "hidden_dim": 2048, "output_dim": 192},
                },
                "train": train,
                "validation": validation,
                "clips": sum(n - 19 for _, n in train),
                "windows": len(starts(episodes, train, 5)),
                "validation_windows": len(starts(episodes, validation, 25)),
                "fits": {"a": {"rng": seed}, "b": {"rng": seed + 1000}},
            }
        )
    return configs
