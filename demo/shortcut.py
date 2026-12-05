"""Controlled nuisance-feature diagnosis after reliance and sampler screening."""

import csv
from time import perf_counter

import numpy as np
import torch

from . import driving, learning
from .pilot import proxy, rollout, tensors, write_csv, write_json


def diagnosis(cfg, data, path, scores, sampler_pass, rank_episodes, match_group):
    with (path / "shortcut_counterfactuals.csv").open(newline="") as file:
        effects = [float(row["brake_delta"]) for row in csv.DictReader(file)
                   if row["arm"] == "correlated"]
    reliant = bool(np.mean(np.abs(effects)) >= .10)
    screen = {"mean_abs_brake_delta": float(np.mean(np.abs(effects))),
              "reliance_pass": reliant, "sampler_pass": sampler_pass}
    write_json(path / "shortcut_gate.json", screen)
    if not (reliant and sampler_pass):
        return
    start = perf_counter()
    step = cfg["checkpoints"][-1]
    k = cfg["group_size"]
    episodes = data["episode_id"]
    aligned = data["x_correlated"][:, -1] == (data["label"] == 0)
    negative = np.flatnonzero(scores["bif"] < 0)
    bif = rank_episodes(negative[np.argsort(scores["bif"][negative])], episodes, k)
    matched = match_group(bif, scores, data)
    if len(bif) != k:
        write_json(path / "shortcut_enrichment.json",
                   {"negative_examples": len(negative), "selected": len(bif), "budget": k})
        return
    write_json(path / "shortcut_enrichment.json", {
        "negative_aligned": int(aligned[bif].sum()), "negative_n": len(bif),
        "matched_aligned": int(aligned[matched].sum()), "matched_n": len(matched),
        "dataset_aligned_rate": float(aligned.mean()),
        "matched_samples": data["sample_id"][matched].tolist()})
    rng = np.random.default_rng([cfg["seed"], 661])
    groups = {"bif": bif,
              "random": rank_episodes(rng.permutation(len(aligned)), episodes, k),
              "loss": rank_episodes(np.argsort(-scores["loss"]), episodes, k),
              "alignment_oracle": rank_episodes(rng.permutation(np.flatnonzero(aligned)), episodes, k)}
    if any(len(rows) != k for rows in groups.values()):
        raise ValueError("Shortcut selection could not supply an equal per-arm weight budget")
    x, y, hx, mask = tensors(data, "correlated", .1)
    model, checkpoint = learning.load(path / "correlated", step, x.shape[1])
    order = learning.batch_order(len(x), cfg["batch"], cfg["intervention_steps"], cfg["seed"] + 961)
    np.savez_compressed(path / "shortcut_minibatches.npz", **{str(i): b for i, b in enumerate(order)})
    zeros, ones = hx.clone(), hx.clone()
    zeros[:, -1], ones[:, -1] = 0, 1
    bank = driving.scenarios(cfg, "ood")
    safety, rollout_rows, metrics = [], [], []
    for name, rows in groups.items():
        weight = torch.ones(len(x))
        weight[rows] -= cfg["weight_delta"]
        updated = learning.resume(model, checkpoint, x, y, order, weight, cfg["lr"])
        with torch.no_grad():
            diff = updated(ones).softmax(-1)[:, 0] - updated(zeros).softmax(-1)[:, 0]
            metrics.append({"selection": name, "ids": "|".join(data["sample_id"][rows]),
                            "weight_removed": len(rows) * cfg["weight_delta"],
                            "mean_abs_brake_delta": float(diff.abs().mean()),
                            "G": float(proxy(updated, hx, mask))})
        rollout(safety, rollout_rows, cfg, bank, "ood", data, updated, "correlated", step, .1,
                variant=name)
    write_csv(path / "shortcut_interventions.csv", metrics)
    write_csv(path / "shortcut_intervention_safety.csv", safety)
    write_csv(path / "shortcut_intervention_episodes.csv", rollout_rows)
    write_json(path / "shortcut_compute.json", {"seconds": perf_counter() - start})
