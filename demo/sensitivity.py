"""Check pilot BIF sensitivity to step size, temperature and localisation."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn.functional import cross_entropy

from . import learning
from .attribution import Sampling, diagnostics, influence, sample
from .pilot import proxy, tensors, write_csv, write_json


def run(path):
    cfg = json.loads((path / "config.json").read_text())
    with np.load(path / "dataset.npz") as file:
        data = dict(file)
    with (path / "clean" / "influence.csv").open(newline="") as file:
        original = list(csv.DictReader(file))
    x, y, hx, mask = tensors(data, "clean")
    settings = Sampling(**cfg["sgld"])
    variants = {"half_step": replace(settings, step=settings.step / 2, burn=settings.burn * 2,
                                     thin=settings.thin * 2),
                "half_beta": replace(settings, beta=settings.beta / 2),
                "double_gamma": replace(settings, gamma=settings.gamma * 2, step=settings.step / 2,
                                        burn=settings.burn * 2, thin=settings.thin * 2)}
    summary, full = [], []
    for step in (cfg["checkpoints"][1], cfg["checkpoints"][-1]):
        model, _ = learning.load(path / "clean", step, x.shape[1])
        by_id = {row["sample_id"]: float(row["bif"]) for row in original if int(row["step"]) == step}
        base = np.array([by_id[i] for i in data["sample_id"]])
        eligible = np.abs(base) > cfg["sample_effect"]

        def loss(m, indices):
            return cross_entropy(m(x[indices]), y[indices], reduction="none")

        def observable(m):
            return proxy(m, hx, mask)

        for name, variant in variants.items():
            start = perf_counter()
            losses, targets, radii = sample(model, loss, observable, len(x), variant, cfg["seed"] + 100)
            estimate, lo, hi, _ = influence(losses, targets, variant.beta)
            summary.append({"stage": step, "variant": name, "settings": variant.__dict__,
                            "spearman": float(spearmanr(base, estimate).statistic),
                            "n_above_threshold": int(eligible.sum()),
                            "sign_agreement": float((np.sign(base[eligible]) ==
                                                     np.sign(estimate[eligible])).mean())
                            if eligible.any() else None,
                            "G_mean": float(targets.mean()), "radius_mean": float(radii.mean()),
                            "target_diagnostics": diagnostics(targets), "seconds": perf_counter() - start})
            for i, sample_id in enumerate(data["sample_id"]):
                full.append({"step": step, "variant": name, "sample_id": sample_id,
                             "bif": estimate[i], "mc_low": lo[i], "mc_high": hi[i]})
    write_json(path / "sensitivity.json", summary)
    write_csv(path / "sensitivity.csv", full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output)
