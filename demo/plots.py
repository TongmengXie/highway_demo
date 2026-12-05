"""Render figures using recorded pilot outputs."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot(path):
    from .summaries import paired_summary
    paired_summary(path)
    figures = path / "figures"
    figures.mkdir(exist_ok=True)
    e0_path = path / "e0.json"
    if e0_path.exists():
        e0 = json.loads(e0_path.read_text())
        y = np.arange(len(e0))
        bif = np.array([row["sgld"] for row in e0])
        bounds = np.array([row["mc_interval"] for row in e0]).T
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.errorbar(bif, y, xerr=[bif - bounds[0], bounds[1] - bif], fmt="o", label="SGLD")
        ax.scatter([row["finite_difference"] for row in e0], y, marker="x", label="Quadrature difference")
        ax.set(yticks=y, yticklabels=[f"β {r['settings']['beta']:g}, γ {r['settings']['gamma']:g}, "
                                    f"step {r['settings']['step']:g}" for r in e0],
               xlabel="Derivative per unit sample weight", title="E0 posterior sanity check")
        ax.legend()
        save(fig, figures / "e0.png")

    influence = read(path / "clean" / "influence.csv")
    if influence:
        steps = sorted({int(row["step"]) for row in influence})
        keys = [row["sample_id"] for row in influence if int(row["step"]) == steps[0]]
        values = {(int(row["step"]), row["sample_id"]): float(row["bif"]) for row in influence}
        matrix = np.array([[values[step, sample_id] for step in steps] for sample_id in keys])
        indices = np.argsort(matrix[:, -1])
        magnitude = max(np.quantile(np.abs(matrix), .995), 1e-12)
        fig, ax = plt.subplots(figsize=(7, 5))
        image = ax.imshow(matrix[indices], cmap="RdBu", vmin=-magnitude, vmax=magnitude, aspect="auto")
        ax.set(xticks=range(len(steps)), xticklabels=steps, xlabel="Training updates",
               ylabel="Sample IDs ordered by final BIF", title="Checkpoint-local BIF estimates")
        fig.colorbar(image, ax=ax, label="Expected ΔG per unit weight")
        save(fig, figures / "influence_heatmap.png")

    results = read(path / "interventions.csv")
    if results:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for ax, metric, title in zip(axes, ("posterior", "adam"), ("Posterior tilt", "Matched Adam")):
            points = [row for row in results if row[metric] and
                      (row["group"] != "individual" if metric == "posterior" else row["group"] == "individual")]
            estimate = np.array([float(row[metric]) for row in points])
            lower = np.array([float(row[f"{metric}_low"]) for row in points])
            upper = np.array([float(row[f"{metric}_high"]) for row in points])
            ax.errorbar([float(row["bif"]) for row in points], estimate,
                        yerr=[estimate - lower, upper - estimate], fmt="o", alpha=.65)
            ax.axhline(0, color="grey", lw=.75)
            ax.axvline(0, color="grey", lw=.75)
            ax.set(xlabel="Predicted ΔG per unit weight", ylabel="Measured ΔG per unit weight", title=title)
        save(fig, figures / "intervention_fidelity.png")

    stage = read(path / "stage_interventions.csv")
    if stage:
        fig, ax = plt.subplots(figsize=(6, 4))
        candidates = sorted({r["sample_id"] for r in stage if r["group"] == "candidate_flip"})
        counts = json.loads((path / "stagewise.json").read_text())
        for sample_id in candidates:
            rows = [r for r in stage if r["sample_id"] == sample_id and r["group"] == "candidate_flip"]
            centre = np.array([float(r["adam"]) for r in rows])
            low = [float(r["adam_low"]) for r in rows]
            high = [float(r["adam_high"]) for r in rows]
            ax.errorbar([int(r["step"]) for r in rows], centre, yerr=[centre-low, high-centre],
                        fmt="o-", label=sample_id)
        controls = sorted({r["sample_id"] for r in stage if r["group"] == "random"})
        for index, sample_id in enumerate(controls):
            rows = [r for r in stage if r["sample_id"] == sample_id and r["group"] == "random"]
            centre = np.array([float(r["adam"]) for r in rows])
            low = [float(r["adam_low"]) for r in rows]
            high = [float(r["adam_high"]) for r in rows]
            ax.errorbar([int(r["step"]) for r in rows], centre, yerr=[centre-low, high-centre],
                        fmt="o-", color="grey", alpha=.4, label="Random controls" if index == 0 else None)
        if candidates or controls:
            ax.legend()
        ax.axhline(0, color="grey", lw=.75)
        ax.set(xlabel="Training updates", ylabel="Matched Adam ΔG per unit weight",
               title=f"{counts['candidate_count']}/{counts['n']} candidates, "
                     f"{counts['validated_in_pilot']} supported in pilot")
        save(fig, figures / "stagewise_interventions.png")

    safety = read(path / "safety.csv")
    counterfactual = read(path / "shortcut_counterfactuals.csv")
    if safety and counterfactual:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        arms = ("correlated", "uncorrelated")
        for arm in arms:
            deltas = [float(row["brake_delta"]) for row in counterfactual if row["arm"] == arm]
            axes[0].hist(deltas, bins=np.linspace(-.15, .95, 23), alpha=.55, label=arm)
            rows = sorted([row for row in safety if row["model"] == arm and row["split"] == "ood"],
                          key=lambda row: float(row["alignment"]))
            axes[1].plot([float(row["alignment"]) for row in rows], [float(row["S"]) for row in rows],
                         "o-", label=arm)
        clean = [float(row["S"]) for row in safety if row["model"] == "clean" and row["split"] == "ood"]
        axes[1].axhline(clean[-1], color="grey", ls="--", label="clean baseline")
        axes[0].set(xlabel="Brake probability at b=1 minus b=0", ylabel="Paired hazard states",
                    title="Shortcut reliance")
        axes[1].set(xlabel="Probability nuisance agrees with expert", ylabel="Collision-free proportion",
                    title="Shifted closed-loop bank", ylim=(0, 1.03))
        for ax in axes:
            ax.legend()
        save(fig, figures / "shortcut_and_safety.png")

    proxies = [row for row in read(path / "proxy.csv") if row["arm"] == "clean"]
    if safety and proxies:
        closed = {row["step"]: float(row["S"]) for row in safety
                  if row["model"] == "clean" and row["split"] == "ood"}
        fig, ax = plt.subplots(figsize=(6, 4))
        for row in proxies:
            x, y = float(row["G"]), closed[row["step"]]
            ax.scatter(x, y, color="tab:blue")
            ax.annotate(row["step"], (x, y), xytext=(5, 5), textcoords="offset points")
        ax.set(xlabel="Two-second action-safety proxy G", ylabel="Eight-second safety S",
               title="Clean policy checkpoints on separate banks")
        save(fig, figures / "proxy_vs_closed_loop.png")

    prevalence = read(path / "stage_pair_prevalence.csv")
    if prevalence:
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = [f"{r['early']}→{r['late']}" for r in prevalence]
        ax.plot(labels, [int(r["opposite_point_estimates"]) / int(r["n"]) for r in prevalence],
                "o-", label="Opposite point estimates")
        ax.plot(labels, [int(r["opposite_beyond_threshold_and_intervals"]) / int(r["n"])
                         for r in prevalence], "s-", label="Exceed threshold and intervals")
        ax.tick_params(axis="x", rotation=45)
        ax.set(xlabel="Checkpoint pair", ylabel="Fraction of training examples",
               title="Prevalence of apparent sign reversals")
        ax.legend()
        save(fig, figures / "stagewise_prevalence.png")

    shortcut = read(path / "shortcut_interventions.csv")
    if shortcut:
        post_safety = {r["variant"]: float(r["S"]) for r in read(path / "shortcut_intervention_safety.csv")}
        paired = {r["variant"]: r for r in read(path / "paired_rollout_differences.csv")
                  if r["model"] == "correlated" and r["comparison"].endswith("/random")
                  and r["metric"] == "S"}
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for index, row in enumerate(shortcut):
            selection = row["selection"]
            axes[0].scatter(index, float(row["mean_abs_brake_delta"]), color="tab:purple")
            if selection in paired:
                effect = paired[selection]
                value = post_safety[selection]
                confidence = [[float(effect["delta"]) - float(effect["low"])],
                              [float(effect["high"]) - float(effect["delta"])]]
                axes[1].errorbar(index, value, yerr=confidence, fmt="o", color="tab:blue")
            else:
                axes[1].scatter(index, post_safety[selection], color="grey")
        names = [r["selection"].replace("_", " ") for r in shortcut]
        axes[0].set(ylabel="Mean absolute change in brake probability", title="Nuisance sensitivity")
        axes[1].set(ylabel="Collision-free proportion", title="OOD safety with paired differences")
        for ax in axes:
            ax.set(xticks=range(len(names)), xticklabels=names)
            ax.tick_params(axis="x", rotation=30)
        save(fig, figures / "shortcut_interventions.png")
