"""Optional full-data LeWM pretraining. Retain only the three downstream modules."""

import argparse
from pathlib import Path

from changejepa.paths import WEIGHTS
from changejepa.protocol import TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--split", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--blosc-library", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Read a minibatch sample and build the model only"
    )
    a = parser.parse_args()
    if not a.check:
        if not a.output or a.workers < 1:
            parser.error("Provide a new output directory and at least one data worker")
        a.output = a.output.resolve()
        a.output.mkdir(parents=True, exist_ok=False)

    from changejepa.pretraining import run

    run(a)


if __name__ == "__main__":
    main()
