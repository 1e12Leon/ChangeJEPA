"""Closed-loop evaluation on the same held-out RGB pairs as the paper."""

import argparse
from pathlib import Path

from changejepa.paths import WEIGHTS
from changejepa.protocol import TASKS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--split", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--fit", choices=("a", "b"), default="a")
    p.add_argument("--run", type=Path)
    p.add_argument(
        "--cohort", type=int, choices=(42, 43, 44), help="Default runs all three groups of 50"
    )
    p.add_argument("--output", type=Path)
    a = p.parse_args()

    from changejepa.evaluation import run

    run(a)


if __name__ == "__main__":
    main()
