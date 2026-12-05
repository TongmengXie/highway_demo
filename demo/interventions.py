"""Paired checkpoint-local posterior and optimiser interventions."""

import csv
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn.functional import cross_entropy

from . import driving, learning
from .attribution import Sampling, interval, sample
from .pilot import proxy, rollout, tensors, write_csv, write_json


def read_scores(path, cfg, data, arm):
    with (path / arm / "influence.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    by_stage = {}
    for step in cfg["checkpoints"]:
        stage = {row["sample_id"]: row for row in rows if int(row["step"]) == step}
        by_stage[step] = {key: np.array([float(stage[i][key]) for i in data["sample_id"]])
                          for key in ("bif", "mc_low", "mc_high", "gradient", "tracin_cp", "loss", "random")}
    return by_stage


def unique_episodes(order, episode, k):
    selected, used = [], set()
    for i in order:
        if episode[i] not in used:
            selected.append(i)
            used.add(episode[i])
        if len(selected) == k:
            break
    return np.array(selected, dtype=int)


def match_group(selected, scores, data):
    controls = []
    raw = data["x"]
    label, episodes = data["label"], data["episode_id"]
    scale = max(scores["loss"].std(), 1e-8)
    for i in selected:
        eligible = np.flatnonzero((label == label[i]) & (episodes == episodes[i]))
        eligible = np.setdiff1d(eligible, np.r_[selected, controls])
        if eligible.size:
            distance = np.linalg.norm(raw[eligible] - raw[i], axis=1)
            distance += abs(scores["loss"][eligible] - scores["loss"][i]) / scale
            controls.append(eligible[distance.argmin()])
    return np.array(controls, dtype=int)


def rank_groups(scores, data, k):
    episode = data["episode_id"]
    groups = {}
    for name, value in (("positive", -scores["bif"]), ("negative", scores["bif"]),
                        ("near_zero", np.abs(scores["bif"])), ("random", scores["random"]),
                        ("gradient", scores["gradient"]), ("tracin_cp", scores["tracin_cp"]),
                        ("high_loss", -scores["loss"])):
        groups[name] = unique_episodes(np.argsort(value), episode, k)
    matched = match_group(groups["negative"], scores, data)
    if matched.size:
        groups["matched"] = matched
    return groups


def estimator_gate(rows):
    for row in rows:
        probes = [row["observable"], *row["covariance_probes"]]
        if any(p["rhat"] is None or p["rhat"] >= 1.10 or p["ess"] < 100 for p in probes):
            return False
    return True


def run_interventions(cfg, data, path):
    import json

    diagnostics = {arm: json.loads((path / arm / "posterior_diagnostics.json").read_text())
                   for arm in ("clean", "correlated")}
    final_step = cfg["checkpoints"][-1]
    result = {"pilot_only": True, "clean_final_sampler_pass": estimator_gate(diagnostics["clean"][-1:]),
              "all_clean_stages_sampler_pass": estimator_gate(diagnostics["clean"]),
              "correlated_final_sampler_pass": estimator_gate(diagnostics["correlated"][-1:])}
    write_json(path / "estimator_gate.json", result)
    from .shortcut import diagnosis
    diagnosis(cfg, data, path, read_scores(path, cfg, data, "correlated")[final_step],
              result["correlated_final_sampler_pass"], unique_episodes, match_group)
    if not result["clean_final_sampler_pass"]:
        return
    all_scores = read_scores(path, cfg, data, "clean")
    scores = all_scores[final_step]
    groups = rank_groups(scores, data, cfg["group_size"])
    rng = np.random.default_rng([cfg["seed"], 211])
    groups["representative"] = unique_episodes(rng.permutation(len(data["label"])),
                                                 data["episode_id"], 3 * cfg["group_size"])
    interventions, safety, episodes = [], [], []
    x, y, hx, mask = tensors(data, "clean")
    bank = driving.scenarios(cfg, "ood")
    settings = Sampling(**cfg["sgld"])
    delta = cfg["weight_delta"]
    branch_orders = [learning.batch_order(len(x), cfg["batch"], cfg["intervention_steps"],
                                          cfg["seed"] + 900 + i)
                     for i in range(cfg["intervention_orders"])]
    np.savez_compressed(path / "intervention_orders.npz",
                        **{f"{order_id}-{step}": batch for order_id, order in enumerate(branch_orders)
                           for step, batch in enumerate(order)})
    model, checkpoint = learning.load(path / "clean", final_step, x.shape[1])

    def loss(m, indices):
        return cross_entropy(m(x[indices]), y[indices], reduction="none")

    def observable(m):
        return proxy(m, hx, mask)

    def paired_adam(rows, current_model, current_checkpoint, branch_y=y):
        effects = []
        replicas = None
        for order in branch_orders:
            pair = []
            for sign in (-1, 1):
                weight = torch.ones(len(x))
                weight[rows] += sign * delta
                pair.append(learning.resume(current_model, current_checkpoint, x, branch_y,
                                            order, weight, cfg["lr"]))
            with torch.no_grad():
                effects.append(float((observable(pair[1]) - observable(pair[0])) / (2 * delta)))
            if replicas is None:
                replicas = pair
        return np.asarray(effects), replicas

    def append_result(name, rows, step, stage_scores, current_model, current_checkpoint,
                      posterior=True, group_rollout=False):
        start = perf_counter()
        posterior_stats = [None, None, None]
        if posterior:
            tilted = []
            for sign in (-1, 1):
                _, targets, _ = sample(current_model, loss, observable, len(x), settings,
                                       cfg["seed"] + 300, (rows, sign * delta))
                tilted.append(targets.mean(axis=1))
            posterior_stats = [float(v) for v in interval((tilted[1] - tilted[0]) / (2 * delta))]
        effects, replicas = paired_adam(rows, current_model, current_checkpoint)
        mean, low, high = map(float, interval(effects))
        interventions.append({"step": step, "group": name,
                              "samples": "|".join(data["sample_id"][rows]),
                              **{key: float(stage_scores[key][rows].sum())
                                 for key in ("bif", "gradient", "tracin_cp", "loss", "random")},
                              "posterior": posterior_stats[0], "posterior_low": posterior_stats[1],
                              "posterior_high": posterior_stats[2], "adam": mean, "adam_low": low,
                              "adam_high": high, "orders": "|".join(map(str, effects)),
                              "seconds": perf_counter() - start})
        if group_rollout:
            for sign, replica in zip(("-", "+"), replicas):
                rollout(safety, episodes, cfg, bank, "ood", data, replica, "clean", step, None,
                        variant=f"{name}:{sign}")

    for name, rows in groups.items():
        if name != "representative":
            append_result(name, rows, final_step, scores, model, checkpoint, group_rollout=True)
    tested = sorted(set(np.concatenate(list(groups.values()))))
    for i in tested:
        append_result("individual", np.array([i]), final_step, scores, model, checkpoint, posterior=False)
    write_csv(path / "interventions.csv", interventions)
    write_csv(path / "intervention_safety.csv", safety)
    write_csv(path / "intervention_episodes.csv", episodes)

    selected = data["raw"][:, 6].argmin()
    corrupted = y.clone()
    corrupted[selected] = (y[selected] + 1) % 3
    effects, _ = paired_adam(np.array([selected]), model, checkpoint, corrupted)
    write_json(path / "mislabelled_control.json", {
        "sample_id": data["sample_id"][selected], "expert_label": int(y[selected]),
        "changed_label": int(corrupted[selected]), "adam_derivatives": effects.tolist(),
        "control_changes_labels_during_continuation": True})

    report = {}
    individual = [row for row in interventions if row["group"] == "individual"]
    adam = np.array([row["adam"] for row in individual])
    relevant = np.abs(adam) > cfg["sample_effect"]
    for key in ("bif", "gradient", "tracin_cp", "loss", "random"):
        value = np.array([row[key] for row in individual])
        if key == "loss":
            value = -value
        rho = float(spearmanr(value, adam).statistic) if np.ptp(value) and np.ptp(adam) else None
        ranking = np.argsort(value)[:cfg["group_size"]]
        report[key] = {"spearman": rho, "n": len(adam), "n_above_threshold": int(relevant.sum()),
                       "harmful_precision_at_k": float((adam[ranking] < -cfg["sample_effect"]).mean()),
                       "sign_agreement": float((np.sign(value[relevant]) ==
                                                np.sign(adam[relevant])).mean()) if relevant.any() else None}
    write_json(path / "fidelity.json", report)

    if result["all_clean_stages_sampler_pass"]:
        threshold = cfg["sample_effect"]
        early_step = cfg["checkpoints"][1]
        early = all_scores[early_step]
        positive_early = early["mc_low"] > threshold
        negative_early = early["mc_high"] < -threshold
        positive_late = scores["mc_low"] > threshold
        negative_late = scores["mc_high"] < -threshold
        flips = (positive_early & negative_late) | (negative_early & positive_late)
        stable = (positive_early & positive_late) | (negative_early & negative_late)
        stage_rows = []
        for name, order in (("candidate_flip", np.flatnonzero(flips)),
                            ("stable", np.flatnonzero(stable)),
                            ("random", rng.permutation(len(x)))):
            for idx in unique_episodes(order, data["episode_id"], cfg["group_size"]):
                for step in (early_step, final_step):
                    stage_model, stage_checkpoint = learning.load(path / "clean", step, x.shape[1])
                    effects, _ = paired_adam(np.array([idx]), stage_model, stage_checkpoint)
                    mean, low, high = map(float, interval(effects))
                    stage_rows.append({"group": name, "sample_id": data["sample_id"][idx], "step": step,
                                       "bif": float(all_scores[step]["bif"][idx]), "adam": mean,
                                       "adam_low": low, "adam_high": high})
        write_csv(path / "stage_interventions.csv", stage_rows)
        validated = 0
        for sample_id in {row["sample_id"] for row in stage_rows if row["group"] == "candidate_flip"}:
            pair = [row for row in stage_rows if row["group"] == "candidate_flip" and row["sample_id"] == sample_id]
            signs = [1 if row["adam_low"] > threshold else -1 if row["adam_high"] < -threshold else 0
                     for row in pair]
            validated += int(signs[0] * signs[1] == -1 and
                             all(sign * row["bif"] > 0 for sign, row in zip(signs, pair)))
        write_json(path / "stagewise.json", {"early": early_step, "late": final_step,
                                            "candidate_count": int(flips.sum()), "n": len(x),
                                            "validated_in_pilot": validated})
