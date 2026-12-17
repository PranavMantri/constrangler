"""Run the 120 memory interventions on locally prepared, aligned Gemma inputs.

The public scalar data support offline scoring in commshift.activation.
This module is for checkpoint owners with compatible tokenized inputs.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from .branch_memory import Gemma, caches, readout
from .route_packet import ROOT, Route, options, test_cases


def validate(pair, call, rows):
    if not __debug__:
        raise RuntimeError("Run without -O so the attention checks are active.")
    if len(pair) != 2 or any(len(t) != ROOT for t in pair):
        raise ValueError(f"Expected two stems of length {ROOT}")
    if pair[0][:83] != pair[1][:83] or pair[0][123:] != pair[1][123:]:
        raise ValueError("Stems differ outside the notice window")
    if len(call) != 22 or call[0] != 48 or call[-1] != 49:
        raise ValueError("Expected a 22-token first tool call")
    if not rows or len(set(r["case"] for r in rows)) != len(rows):
        raise ValueError("Provide a different case ID for each row")
    test_cases(rows)


@torch.inference_mode()
def run(pair, call, rows, threads=8):
    validate(pair, call, rows)
    model = Gemma(threads)
    memory = caches(pair, model)
    print("Both prefixes cached.", flush=True)
    names = list(options())
    for i in range(0, len(rows), 2):
        batch = rows[i : i + 2]
        packet = Route(pair, call, batch)
        hidden, _ = model.run(packet, memory)
        assert packet.layer == 30
        values = readout(model, hidden, packet.idx)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite readout")
        for a, b in [
            ("q_15", "b0_15"),
            ("every_15", "b1_15"),
            ("q_00", "b0_00"),
            ("every_00", "b0_00"),
            ("before", "b0_00"),
        ]:
            if not np.array_equal(values[:, names.index(a)], values[:, names.index(b)]):
                raise ValueError(f"Control mismatch for {a} and {b}")
        for row, case in zip(batch, values, strict=True):
            for name, v in zip(names, case, strict=True):
                yield dict(
                    case=row["case"],
                    path=name,
                    open_logit=float(v[2]),
                    wait_logit=float(v[3]),
                    log_normalizer=float(v[6]),
                    probability=float(v[7]),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Local JSON containing pair, call and rows")
    parser.add_argument(
        "output", type=Path, help="New CSV, written with the public activation schema"
    )
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1 or not os.getenv("GEMMA_DIR"):
        parser.error("Set GEMMA_DIR to a local checkpoint and choose a positive thread count.")
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames="case path open_logit wait_logit log_normalizer probability".split(),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(run(payload["pair"], payload["call"], payload["rows"], args.threads))


if __name__ == "__main__":
    main()
