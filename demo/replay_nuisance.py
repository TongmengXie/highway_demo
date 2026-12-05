"""Replay recorded shortcut evaluation arms and log per-step nuisance assignments."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import driving, learning
from .pilot import rollout, tensors, write_csv, write_json
from .summaries import read


def replay(path):
    start = perf_counter()
    cfg = json.loads((path / "config.json").read_text())
    with np.load(path / "dataset.npz") as file:
        data = dict(file)
    original = read(path / "episodes.csv")
    comparison = {(row["model"], row["alignment"], int(row["seed"])): row for row in original
                  if row["split"] == "ood" and row["alignment"]}
    rows, metrics = [], []
    for arm in ("correlated", "uncorrelated"):
        for alignment in (.9, .5, .1):
            x, _, _, _ = tensors(data, arm, alignment)
            stage = cfg["checkpoints"][-1]
            model, _ = learning.load(path / arm, stage, x.shape[1])
            rollout(metrics, rows, cfg, driving.scenarios(cfg, "ood"), "ood", data,
                    model, arm, stage, alignment)
    for row in rows:
        old = comparison[(row["model"], str(row["alignment"]), row["seed"])]
        for field in ("collision", "timeout", "steps", "progress", "speed"):
            if float(row[field]) != float(old[field]):
                raise RuntimeError(f"Replay differs on {row['seed']} in {field}")
    write_csv(path / "shortcut_nuisance_replay.csv", rows)
    write_json(path / "shortcut_replay_compute.json", {"seconds": perf_counter() - start, "episodes": len(rows)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(1)
    replay(parser.parse_args().output)
