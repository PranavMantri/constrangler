"""File handling, invariants and paired estimation for the released measurements."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPERIMENTS = ROOT / "experiments"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, records):
    require(len(records) > 0, f"No rows for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def group(records, *keys):
    index = defaultdict(list)
    for r in records:
        index[tuple(r[k] for k in keys)].append(r)
    return dict(index)


def unique(records, *keys):
    groups = group(records, *keys)
    duplicates = [k for k, v in groups.items() if len(v) != 1]
    require(not duplicates, f"Duplicate {keys}: {duplicates[:2]}")
    return {k: v[0] for k, v in groups.items()}


def total(block, name):
    return sum(int(x[name]) for x in block)


def average(block, name):
    return fmean(float(x[name]) for x in block)


def close(x, y, name, tol=1e-6):
    require(math.isclose(x, y, abs_tol=tol, rel_tol=0), f"{name}: {x} != {y}")


def paired_values(records, task, arm, left, right, metric, scale=1.0):
    """Average within each task before differencing. Require identical task support."""
    means = {
        k: average(g, metric) for k, g in group(records, task, arm).items() if k[1] in (left, right)
    }
    tasks = sorted({i for i, _ in means})
    require(tasks and len(means) == 2 * len(tasks), f"Unpaired tasks for {left} vs {right}")
    return [(means[i, right] - means[i, left]) * scale for i in tasks]


def bootstrap(values, level=95, repeats=30_000, seed=3202416):
    """Percentile interval for paired task effects, using a reproducible sequence."""
    import numpy as np

    x = np.asarray(values, dtype=float)
    require(x.ndim == 1 and x.size > 1 and np.isfinite(x).all(), "Need paired task values")
    rng = np.random.default_rng(seed)
    means = np.concatenate(
        [
            x[rng.integers(len(x), size=(min(1000, repeats - i), len(x)))].mean(axis=1)
            for i in range(0, repeats, 1000)
        ]
    )
    return [float(a) for a in np.percentile(means, [50 - level / 2, 50 + level / 2])]


def program_interval(values, level, repeats):
    """Reproduce the 32-function experiment's multinomial resampling scheme."""
    import numpy as np

    x = np.asarray(values, dtype=float)
    require(x.shape == (32,) and np.isfinite(x).all(), "Expected 32 function effects")
    weights = np.random.default_rng(14122026).multinomial(32, np.full(32, 1 / 32), repeats)
    return [float(a) for a in np.percentile(weights @ x / 32, [50 - level / 2, 50 + level / 2])]


class Estimates:
    """Always collect point estimates. Resample only on explicit request."""

    def __init__(self, intervals=False):
        self.intervals = intervals
        self.results = []

    def add(self, label, values, *, level=95, unit="pp", repeats=30_000, interval=bootstrap):
        row = dict(contrast=label, unit=unit, clusters=len(values), estimate=fmean(values))
        if self.intervals:
            low, high = interval(values, level, repeats)
            row.update(level=level, draws=repeats, lower=low, upper=high)
        self.results.append(row)
        return row
