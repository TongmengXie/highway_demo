"""Exploratory paired Adam reweighting with guaranteed per-example exposure."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata, spearmanr
import torch

from . import learning
from .interventions import rank_groups, read_scores, unique_episodes
from .pilot import proxy, tensors, write_csv, write_json

STAGES = (180, 600)
DELTAS = (0.25, 0.5)
EPOCHS = 2
ORDERS = 4


def run(source, output):
    start = perf_counter()
    cfg = json.loads((source / "config.json").read_text())
    with np.load(source / "dataset.npz") as file:
        data = dict(file)
    scores = read_scores(source, cfg, data, "clean")
    x, y, hx, mask = tensors(data, "clean")
    n_batches = (len(x) + cfg["batch"] - 1) // cfg["batch"]
    orders = [learning.batch_order(len(x), cfg["batch"], EPOCHS * n_batches, cfg["seed"] + 4300 + i)
              for i in range(ORDERS)]
    for order in orders:
        if not np.all(np.bincount(np.concatenate(order), minlength=len(x)) == EPOCHS):
            raise ValueError("An example missed a complete epoch")
    np.savez_compressed(output / "orders.npz", **{f"{i}-{j}": b for i, order in enumerate(orders)
                                                 for j, b in enumerate(order)})
    random = np.random.default_rng([cfg["seed"], 4300])
    representative = unique_episodes(random.permutation(len(x)), data["episode_id"], 24)
    rows, summary = [], []
    for step in STAGES:
        original, checkpoint = learning.load(source / "clean", step, x.shape[1])
        selected = rank_groups(scores[step], data, cfg["group_size"])
        panel = np.unique(np.concatenate([representative, *selected.values()]))
        selections = [(name, ids) for name, ids in selected.items()]
        selections.extend(("individual", np.array([i])) for i in panel)
        with torch.no_grad():
            initial_g = float(proxy(original, hx, mask))
        controls = [learning.resume(original, checkpoint, x, y, order, torch.ones(len(x)), cfg["lr"])
                    for order in orders]
        with torch.no_grad():
            background_g = [float(proxy(model, hx, mask)) for model in controls]
        for delta in DELTAS:
            for name, indices in selections:
                effects = []
                for order in orders:
                    values = []
                    for sign in (-1, 1):
                        weights = torch.ones(len(x))
                        weights[indices] += sign * delta
                        model = learning.resume(original, checkpoint, x, y, order, weights, cfg["lr"])
                        with torch.no_grad():
                            values.append(float(proxy(model, hx, mask)))
                    effects.append((values[1] - values[0]) / (2 * delta))
                rows.append(dict(step=step, delta=delta, group=name,
                                 sample_ids="|".join(data["sample_id"][indices]),
                                 representative=bool(name == "individual" and indices[0] in representative),
                                 exposures_per_row=EPOCHS,
                                 **{key: float(scores[step][key][indices].sum())
                                    for key in ("bif", "gradient", "tracin_cp", "loss", "random")},
                                 effect=float(np.mean(effects)), orders="|".join(map(str, effects))))
            subset = [row for row in rows if row["step"] == step and row["delta"] == delta
                      and row["group"] == "individual"]
            metrics = {}
            for name, subset_rows in (("all", subset),
                                      ("representative", [r for r in subset if r["representative"]])):
                effects = np.array([r["effect"] for r in subset_rows])
                correlations = {}
                for key in ("bif", "gradient", "tracin_cp", "loss", "random"):
                    pred = [r[key] * (-1 if key == "loss" else 1) for r in subset_rows]
                    correlations[key] = (float(spearmanr(pred, effects).statistic)
                                         if np.ptp(effects) and np.ptp(pred) else None)
                metrics[name] = dict(n=len(effects), above_threshold=int(
                    (abs(effects) > cfg["sample_effect"]).sum()), rho=correlations)
            summary.append(dict(step=step, delta=delta, initial_G=initial_g,
                                unweighted_continuation_G=background_g, **metrics))
        write_csv(output / "effects.csv", rows)
        write_json(output / "summary.json", summary)
    write_json(output / "run.json", dict(source=str(source), stages=list(STAGES), deltas=list(DELTAS),
                                        epochs=EPOCHS, orders=ORDERS, updates_per_branch=EPOCHS * n_batches,
                                        seed=cfg["seed"], wall_seconds=perf_counter() - start))


def uncertainty(output):
    """Bootstrap representative rows by trajectory, with one row per trajectory."""
    with (output / "effects.csv").open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["representative"] == "True"]
    rng = np.random.default_rng(4300)
    summaries = []
    for step in STAGES:
        for delta in DELTAS:
            panel = [r for r in rows if int(r["step"]) == step and float(r["delta"]) == delta]
            if not panel:
                raise ValueError(f"No representative rows at checkpoint {step}, weight {delta}")
            trajectories = [r["sample_ids"].split(":")[0] for r in panel]
            if len(set(trajectories)) != len(trajectories):
                raise ValueError("Representative panel has repeated trajectories")
            effects = np.array([float(r["effect"]) for r in panel])
            orders = np.array([[float(x) for x in r["orders"].split("|")] for r in panel])
            draws = rng.integers(len(panel), size=(2000, len(panel)))
            ys = rankdata(effects[draws], axis=1)
            ys -= ys.mean(axis=1, keepdims=True)
            metrics = {}
            for method in ("bif", "gradient", "tracin_cp", "loss", "random"):
                predictions = np.array([float(r[method]) for r in panel])
                if method == "loss":
                    predictions *= -1
                xs = rankdata(predictions[draws], axis=1)
                xs -= xs.mean(axis=1, keepdims=True)
                denom = np.sqrt((xs ** 2).sum(axis=1) * (ys ** 2).sum(axis=1))
                valid = denom > 0
                rho = (xs[valid] * ys[valid]).sum(axis=1) / denom[valid]
                metrics[method] = np.quantile(rho, [.025, .975]).tolist() if len(rho) else None
            summaries.append({"step": step, "delta": delta, "trajectories": len(panel),
                              "spearman_95pct": metrics,
                              "same_nonzero_sign_in_every_order": int(
                                  ((orders.min(axis=1) > 0) | (orders.max(axis=1) < 0)).sum())})
    write_json(output / "representative_uncertainty.json", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/pilot-revised"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if not args.analyse_only:
        run(args.source, args.out)
    uncertainty(args.out)
