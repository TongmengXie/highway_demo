"""Run and preserve the exploratory pilot in a fresh output directory."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.nn.functional import cross_entropy

from . import driving, learning
from .attribution import Sampling, diagnostics, e0, influence, sample


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def tensors(data, arm, alignment=None):
    x = torch.tensor(data[f"x_{arm}"], dtype=torch.float32)
    y = torch.tensor(data["label"], dtype=torch.long)
    raw = (data["hazard_raw"] - data["mean"]) / data["scale"]
    hx = driving.add_nuisance(raw, data["hazard_y"], data["hazard_u"], alignment)
    hx = torch.tensor(hx, dtype=torch.float32)
    mask = torch.tensor(data["hazard_safe"], dtype=torch.float32)
    return x, y, hx, mask


def proxy(model, x, mask):
    return (model(x).softmax(-1) * mask).sum(-1).mean()


def rollout(metrics, episodes, cfg, bank, split, data, model, arm, step, alignment, variant=""):
    nuisance_log = {}

    def act(raw, seed, index):
        if model is None:
            return driving.expert(raw)
        x = (raw - data["mean"]) / data["scale"]
        if alignment is not None:
            reference = driving.expert(raw)
            x = driving.add_nuisance(x, reference, driving.nuisance_u(seed, index), alignment)
            bits, labels = nuisance_log.setdefault(seed, ([], []))
            bits.append(str(int(x[-1])))
            labels.append(str(reference))
        with torch.no_grad():
            logits = model(torch.tensor(x, dtype=torch.float32))
            if cfg.get("policy_execution", "greedy") == "sampled":
                uniform = np.random.default_rng([seed, index, 4127]).random()
                cumulative = logits.softmax(-1).cumsum(-1).numpy()
                return min(int(np.searchsorted(cumulative, uniform, side="right")), 2)
            return int(logits.argmax())

    tag = {"model": arm, "step": step, "split": split, "alignment": alignment, "variant": variant}
    outcomes = driving.evaluate(cfg, bank, act)
    for row in outcomes:
        bits, labels = nuisance_log.get(row["seed"], ([], []))
        episodes.append(tag | row | {"nuisance_bits": "".join(bits), "expert_actions": "".join(labels)})
    collision = sum(row["collision"] for row in outcomes)
    metrics.append(tag | {"collisions": collision, "n": len(outcomes),
                          "S": 1 - collision / len(outcomes),
                          "timeouts": sum(row["timeout"] for row in outcomes),
                          "progress": float(np.mean([row["progress"] for row in outcomes])),
                          "speed": float(np.mean([row["speed"] for row in outcomes]))})


def evaluate(cfg, data, path):
    banks = {split: driving.scenarios(cfg, split) for split in ("id", "ood")}
    episodes, metrics, proxy_rows, counterfactual = [], [], [], []
    for split, bank in banks.items():
        rollout(metrics, episodes, cfg, bank, split, data, None, "expert", -1, None)
    for arm in driving.ARMS:
        alignments = [None] if arm == "clean" else [.9, .5, .1]
        stages = cfg["checkpoints"] if arm == "clean" else cfg["checkpoints"][-1:]
        for step in stages:
            for alignment in alignments:
                x, _, hx, mask = tensors(data, arm, alignment)
                model, _ = learning.load(path / arm, step, x.shape[1])
                with torch.no_grad():
                    value = float(proxy(model, hx, mask))
                proxy_rows.append({"arm": arm, "step": step, "alignment": alignment, "G": value})
                splits = banks if arm == "clean" else ("ood",)
                for split in splits:
                    rollout(metrics, episodes, cfg, banks[split], split, data, model, arm, step, alignment)
                if arm != "clean" and alignment == .5:
                    zeros, ones = hx.clone(), hx.clone()
                    zeros[:, -1], ones[:, -1] = 0, 1
                    with torch.no_grad():
                        p0, p1 = model(zeros).softmax(-1), model(ones).softmax(-1)
                    for i, seed in enumerate(data["hazard_seed"]):
                        counterfactual.append({"arm": arm, "seed": int(seed),
                                               "brake_delta": float(p1[i, 0] - p0[i, 0]),
                                               "G_delta": float(((p1[i] - p0[i]) * mask[i]).sum())})
    write_csv(path / "safety.csv", metrics)
    write_csv(path / "episodes.csv", episodes)
    write_csv(path / "proxy.csv", proxy_rows)
    write_csv(path / "shortcut_counterfactuals.csv", counterfactual)
    clean_s = [row["S"] for row in metrics if row["model"] == "clean" and row["split"] == "ood"]
    clean_g = [row["G"] for row in proxy_rows if row["arm"] == "clean"]
    rho = None if np.ptp(clean_s) == 0 or np.ptp(clean_g) == 0 else float(spearmanr(clean_g, clean_s).statistic)
    gate = cfg["screening"]
    return {"g_sd": float(np.std(clean_g)), "g_s_rho": rho,
            "pass": bool(np.std(clean_g) >= gate["min_g_sd"] and rho is not None and
                         rho >= gate["min_g_s_rho"] and
                         all(row["S"] >= .95 for row in metrics if row["model"] == "expert"))}


def attribute(cfg, data, path, arm):
    alignment = None if arm == "clean" else .1
    x, y, hx, mask = tensors(data, arm, alignment)
    settings = Sampling(**cfg["sgld"])
    rows, diagnostics_rows = [], []
    tracin = np.zeros(len(x))
    for step in cfg["checkpoints"]:
        start = perf_counter()
        model, _ = learning.load(path / arm, step, x.shape[1])

        def loss(m, indices):
            return cross_entropy(m(x[indices]), y[indices], reduction="none")

        def observable(m):
            return proxy(m, hx, mask)

        losses, targets, distances = sample(model, loss, observable, len(x), settings,
                                            cfg["seed"] + 100)
        bif_seconds = perf_counter() - start
        estimate, low, high, per_chain = influence(losses, targets, settings.beta)
        baseline_start = perf_counter()
        params = dict(model.named_parameters())
        gradient = torch.autograd.grad(observable(model), tuple(params.values()))

        def all_losses(parameters):
            prediction = torch.func.functional_call(model, parameters, (x,))
            return cross_entropy(prediction, y, reduction="none")

        loss_values, directional = torch.func.jvp(all_losses, (params,), (dict(zip(params, gradient)),))
        dot = -directional.detach().numpy()
        if step > 0:
            tracin += cfg["lr"] * dot
        random = np.random.default_rng([cfg["seed"], step]).normal(size=len(x))
        for i, sample_id in enumerate(data["sample_id"]):
            rows.append({"sample_id": sample_id, "episode_id": data["episode_id"][i], "step": step,
                         "action": int(y[i]), "bif": estimate[i], "mc_low": low[i], "mc_high": high[i],
                         "gradient": dot[i], "tracin_cp": tracin[i],
                         "loss": float(loss_values[i].detach()), "random": random[i]})
        covariance_diagnostics = []
        order = np.argsort(estimate)
        probe_rows = order[np.linspace(0, len(x) - 1, 21, dtype=int)]
        for i in probe_rows:
            d = diagnostics((losses[:, :, i] - losses[:, :, i].mean()) * (targets - targets.mean()))
            covariance_diagnostics.append({"sample_id": data["sample_id"][i], **d})
        np.savez_compressed(path / arm / f"posterior-{step}.npz", G=targets, distance=distances,
                            chain_influence=per_chain, scores=estimate)
        diagnostics_rows.append({"step": step, "sgld_seconds": bif_seconds,
                                 "gradient_baseline_seconds": perf_counter() - baseline_start,
                                 "observable": diagnostics(targets), "radius": diagnostics(distances),
                                 "mean_radius": float(distances.mean()),
                                 "covariance_probes": covariance_diagnostics})
    write_csv(path / arm / "influence.csv", rows)
    write_json(path / arm / "posterior_diagnostics.json", diagnostics_rows)
    return rows, diagnostics_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "e0", "testbed", "attribution", "intervention", "plot"),
                        default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text())
    path = args.out
    path.mkdir(parents=True, exist_ok=True)
    existing = path / "config.json"
    if existing.exists() and json.loads(existing.read_text()) != cfg:
        parser.error("Output directory was used with a different configuration")
    if args.stage in {"all", "testbed"} and (path / "dataset.npz").exists():
        parser.error("Use a fresh output directory to regenerate or train")
    write_json(existing, cfg)
    write_json(path / "versions.json", {"python": platform.python_version(),
                                       "platform": platform.platform(),
                                       **{name: version(name) for name in
                                          ("torch", "numpy", "scipy", "highway-env", "gymnasium",
                                           "pandas", "pygame", "matplotlib")}})
    timings = {}
    if args.stage in {"all", "e0"}:
        start = perf_counter()
        write_json(path / "e0.json", e0())
        timings["e0"] = perf_counter() - start
    if args.stage in {"all", "testbed"}:
        start = perf_counter()
        data = driving.collect(cfg)
        np.savez_compressed(path / "dataset.npz", **data)
        labels = data["label"]
        write_json(path / "data_audit.json", {
            "samples": len(labels), "episodes": len(np.unique(data["episode_id"])),
            "expert_training_collisions": int(data["expert_train"][:, 1].sum()),
            "action_counts": np.bincount(labels, minlength=3).tolist(),
            "id_ranges": cfg["id_ranges"], "ood_ranges": cfg["ood_ranges"],
            "finite_states": bool(np.isfinite(data["raw"]).all()),
            "unique_ids": len(set(data["sample_id"])), "hazard_mask_counts": {
                "".join(map(str, mask.astype(int))): int(count) for mask, count in zip(
                    *np.unique(data["hazard_safe"], axis=0, return_counts=True))},
            "nuisance_alignment": {arm: float(np.mean(data[f"x_{arm}"][:, -1] == (labels == 0)))
                                   for arm in ("correlated", "uncorrelated")}})
        for arm in driving.ARMS:
            arm_path = path / arm
            arm_path.mkdir(exist_ok=True)
            x, y, _, _ = tensors(data, arm)
            learning.train(cfg, x, y, arm_path)
        write_json(path / "testbed_gate.json", evaluate(cfg, data, path))
        timings["testbed"] = perf_counter() - start
    if args.stage in {"all", "attribution", "intervention"}:
        from .interventions import run_interventions
        start = perf_counter()
        with np.load(path / "dataset.npz") as file:
            data = dict(file)
        testbed_pass = json.loads((path / "testbed_gate.json").read_text())["pass"]
        e0_pass = all(row["pass"] for row in json.loads((path / "e0.json").read_text()))
        if args.stage == "all" and not (testbed_pass and e0_pass):
            print("Exploratory gate stopped neural attribution. See e0.json and testbed_gate.json.")
        else:
            if not (testbed_pass and e0_pass):
                parser.error("Neural attribution requires passing E0 and testbed gates")
            if args.stage != "intervention":
                for arm in ("clean", "correlated"):
                    attribute(cfg, data, path, arm)
            if args.stage != "attribution":
                run_interventions(cfg, data, path)
        timings["attribution_pipeline"] = perf_counter() - start
    if args.stage in {"all", "plot"}:
        from .plots import plot
        plot(path)
    if timings:
        timings_path = path / "compute_seconds.json"
        previous = json.loads(timings_path.read_text()) if timings_path.exists() else {}
        write_json(timings_path, previous | timings)


if __name__ == "__main__":
    main()
