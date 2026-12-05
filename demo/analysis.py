"""Descriptive uncertainty and all-pair stage summaries for the exploratory run."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .pilot import write_csv, write_json
from .summaries import read


def bootstrap_mean(values, rng):
    replicates = values[rng.integers(len(values), size=(2000, len(values)))].mean(axis=1)
    return {"n": len(values), "mean": float(values.mean()),
            "interval": np.quantile(replicates, [.025, .975]).tolist()}


def analyse(path):
    rng = np.random.default_rng(20261204)
    cfg = json.loads((path / "config.json").read_text())
    counterfactual = read(path / "shortcut_counterfactuals.csv")
    if counterfactual:
        arrays = {}
        output = {}
        for arm in ("correlated", "uncorrelated"):
            rows = sorted([row for row in counterfactual if row["arm"] == arm], key=lambda r: int(r["seed"]))
            for metric in ("brake_delta", "G_delta"):
                values = np.array([float(row[metric]) for row in rows])
                arrays[arm, metric] = values
                output[f"{arm}_{metric}"] = bootstrap_mean(values, rng)
        output["paired_difference_in_absolute_brake_delta"] = bootstrap_mean(
            abs(arrays["correlated", "brake_delta"]) - abs(arrays["uncorrelated", "brake_delta"]), rng)
        baseline = read(path / "episodes.csv")
        for arm in ("correlated", "uncorrelated"):
            by_arm = [r for r in baseline if r["model"] == arm and r["split"] == "ood"]
            aligned = {r["seed"]: int(r["collision"]) for r in by_arm if r["alignment"] == "0.9"}
            reversed_ = {r["seed"]: int(r["collision"]) for r in by_arm if r["alignment"] == "0.1"}
            if aligned.keys() != reversed_.keys():
                raise ValueError("Shortcut evaluation banks differ")
            output[f"{arm}_S_delta_reversed_minus_aligned"] = bootstrap_mean(
                np.array([aligned[seed] - reversed_[seed] for seed in aligned]), rng)
        write_json(path / "shortcut_uncertainty.json", output)

    results = [r for r in read(path / "interventions.csv") if r["group"] == "individual"]
    if results:
        # Seed is the trajectory key encoded in each sample ID.
        episodes = np.array([r["samples"].split(":")[0] for r in results])
        units = [np.flatnonzero(episodes == episode) for episode in np.unique(episodes)]
        draws = [np.concatenate([units[i] for i in rng.integers(len(units), size=len(units))])
                 for _ in range(1000)]
        effects = np.array([float(r["adam"]) for r in results])
        output = {}
        for method in ("bif", "gradient", "tracin_cp", "loss", "random"):
            pred = np.array([float(r[method]) for r in results])
            if method == "loss":
                pred *= -1
            rhos = []
            for indices in draws:
                x, y = rankdata(pred[indices]), rankdata(effects[indices])
                if np.ptp(x) and np.ptp(y):
                    rhos.append(np.corrcoef(x, y)[0, 1])
            output[method] = {"trajectory_clusters": len(units),
                              "conditional_spearman_interval": np.quantile(rhos, [.025, .975]).tolist()
                              if rhos else None}
        write_json(path / "fidelity_uncertainty.json", output)
    scores = read(path / "clean" / "influence.csv")
    if scores:
        stages = {}
        for row in scores:
            stages.setdefault(int(row["step"]), {})[row["sample_id"]] = row
        results = []
        threshold = cfg["sample_effect"]
        for early, late in combinations(stages, 2):
            rows = [(first, stages[late][key]) for key, first in stages[early].items()]
            raw = [(float(a["bif"]) * float(b["bif"])) < 0 for a, b in rows]
            qualified = []
            for a, b in rows:
                forward = float(a["mc_low"]) > threshold and float(b["mc_high"]) < -threshold
                reverse = float(a["mc_high"]) < -threshold and float(b["mc_low"]) > threshold
                qualified.append(forward or reverse)
            results.append({"early": early, "late": late, "n": len(rows),
                            "opposite_point_estimates": sum(raw),
                            "opposite_beyond_threshold_and_intervals": sum(qualified)})
        write_csv(path / "stage_pair_prevalence.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    analyse(parser.parse_args().output)
