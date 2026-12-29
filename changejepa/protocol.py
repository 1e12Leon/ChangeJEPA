"""Episode boundaries and the window schedule shared by training and planning."""

TASKS = ("tworoom", "pusht", "reacher", "cube")


def starts(episodes, selected, stride):
    """Include the final complete 25-step window, even if it falls off the stride."""
    import numpy as np

    rows = []
    for ep, n in sorted(selected):
        first, length = episodes[ep]
        if n != length or n < 26:
            raise ValueError("Unexpected episode length")
        block = list(range(first, first + n - 25, stride))
        if block[-1] != first + n - 26:
            block.append(first + n - 26)
        rows.extend(block)
    return np.asarray(rows, dtype=np.int64)
