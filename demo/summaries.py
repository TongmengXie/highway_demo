"""Scenario-paired descriptive summaries for completed exploratory runs."""

import csv

import numpy as np

from .pilot import write_csv


def read(path):
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def paired_summary(path):
    rng = np.random.default_rng(20261204)
    results = []
    for filename in ("episodes.csv", "intervention_episodes.csv", "shortcut_intervention_episodes.csv"):
        groups = {}
        for row in read(path / filename):
            key = tuple(row[key] for key in ("split", "model", "step", "alignment", "variant"))
            groups.setdefault(key, {})[int(row["seed"])] = row
        for key, group in groups.items():
            split, model, step, alignment, variant = key
            if filename == "episodes.csv":
                base_key = (split, "expert", "-1", "", "")
            elif filename == "intervention_episodes.csv" and variant.endswith("+"):
                base_key = (split, model, step, alignment, variant[:-1] + "-")
            elif filename == "shortcut_intervention_episodes.csv":
                base_key = (split, model, step, alignment, "random")
            else:
                continue
            if base_key == key or base_key not in groups:
                continue
            baseline = groups[base_key]
            if group.keys() != baseline.keys():
                raise ValueError("Paired rollout seed mismatch")
            variables = ["collision", "progress", "speed"]
            deltas = np.array([[float(group[seed][metric]) - float(baseline[seed][metric])
                                for metric in variables] for seed in sorted(group)])
            deltas[:, 0] *= -1
            sampled = rng.integers(len(deltas), size=(2000, len(deltas)))
            bounds = np.quantile(deltas[sampled].mean(axis=1), [.025, .975], axis=0)
            for i, metric in enumerate(("S", "progress", "speed")):
                results.append(dict(split=split, model=model, step=step, alignment=alignment,
                                    variant=variant, comparison="/".join(base_key[1:]), n=len(deltas),
                                    metric=metric, delta=deltas[:, i].mean(),
                                    low=bounds[0, i], high=bounds[1, i]))
    write_csv(path / "paired_rollout_differences.csv", results)
