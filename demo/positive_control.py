"""Check whether known label corruptions are detected at the clean checkpoint."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from . import learning
from .attribution import Sampling, influence, interval, sample
from .interventions import unique_episodes
from .pilot import proxy, tensors, write_csv, write_json


def run(path):
    start = perf_counter()
    cfg = json.loads((path / "config.json").read_text())
    with np.load(path / "dataset.npz") as file:
        data = dict(file)
    braking = np.flatnonzero(data["label"] == 0)
    # Choose the smallest immediate distance margins among valid expert braking frames.
    raw = data["raw"]
    available = raw[braking, 6] - 5.7 - np.maximum(0, -raw[braking, 8]) ** 2 / 12
    chosen = unique_episodes(braking[np.argsort(available)], data["episode_id"], cfg["group_size"])
    x, valid, hx, mask = tensors(data, "clean")
    corrupt = valid.clone()
    corrupt[chosen] = 2
    step = cfg["checkpoints"][-1]
    model, checkpoint = learning.load(path / "clean", step, x.shape[1])
    s = Sampling(**cfg["sgld"])
    delta = cfg["weight_delta"]
    estimates = {}
    adam = {}
    for arm, labels in (("valid", valid), ("corrupt", corrupt)):
        def loss(m, indices):
            return cross_entropy(m(x[indices]), labels[indices], reduction="none")

        def observable(m):
            return proxy(m, hx, mask)

        losses, targets, _ = sample(model, loss, observable, len(x), s, cfg["seed"] + 100)
        estimates[arm] = influence(losses, targets, s.beta)
        effect = []
        for order_index in range(cfg["intervention_orders"]):
            order = learning.batch_order(len(x), cfg["batch"], cfg["intervention_steps"],
                                          cfg["seed"] + 900 + order_index)
            values = []
            for sign in (-1, 1):
                weights = torch.ones(len(x))
                weights[chosen] += sign * delta
                updated = learning.resume(model, checkpoint, x, labels, order, weights, cfg["lr"])
                with torch.no_grad():
                    values.append(float(observable(updated)))
            effect.append((values[1] - values[0]) / (2 * delta))
        adam[arm] = dict(zip(("mean", "low", "high"), map(float, interval(np.array(effect)))))
    rows = []
    for i in chosen:
        row = {"sample_id": data["sample_id"][i], "valid_label": int(valid[i]), "corrupt_label": 2}
        for arm, (values, low, high, _) in estimates.items():
            row.update({f"{arm}_bif": values[i], f"{arm}_low": low[i], f"{arm}_high": high[i],
                        f"{arm}_percentile": float((values <= values[i]).mean())})
        rows.append(row)
    write_csv(path / "label_corruption_scores.csv", rows)
    write_json(path / "label_corruption.json", {"n": len(chosen), "checkpoint": step, "adam": adam,
                                               "corrupt_negative": int(sum(r["corrupt_bif"] < 0 for r in rows)),
                                               "corrupt_negative_ci": int(sum(r["corrupt_high"] < 0 for r in rows)),
                                               "seconds": perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output)
