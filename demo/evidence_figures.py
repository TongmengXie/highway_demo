"""Render point-level safety associations, bank distances and current-model BIF."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn.functional import cross_entropy

from . import driving, learning
from .attribution import Sampling, diagnostics, influence, sample
from .pilot import write_csv, write_json
from .rarity_audit import bank_distances
from .summaries import read


def plot_associations(out):
    rows = read(Path("results/rarity-audit/scores.csv"))
    rng = np.random.default_rng(413)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True, layout="constrained")
    result = []
    metrics = ("Low commonality", "5-nearest-neighbour distance", "Inverse time to collision")
    for ax, bank, label in zip(axes, ("ood", "hazard"),
                               ("Collision during a shifted test drive", "Collision depends on the first action")):
        subset = [r for r in rows if r["checkpoint"] == "180" and r["bank"] == bank]
        events = np.array([int(r["outcome_present"]) for r in subset])
        assert len({r["seed"] for r in subset}) == len(subset)
        data = np.array([[-float(r["commonality"]), float(r["knn_distance"]),
                         max(0, float(r["closing"])) / max(float(r["gap"]) - 5, .01)]
                         for r in subset])
        samples = rng.integers(len(events), size=(3000, len(events)))

        def correlation(x, y):
            x = rankdata(x, axis=-1)
            x -= x.mean(axis=-1, keepdims=True)
            y = y - y.mean(axis=-1, keepdims=True)
            numerator = np.sum(x * y, axis=-1)
            denominator = np.sqrt(np.sum(x*x, axis=-1) * np.sum(y*y, axis=-1))
            return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                             where=denominator > 0)

        for i, metric in enumerate(metrics):
            value = float(correlation(data[:, i], events))
            lo, hi = np.nanquantile(correlation(data[:, i][samples], events[samples]), [.025, .975])
            result.append(dict(bank=bank, outcome=label, metric=metric, n=len(events),
                               events=int(events.sum()), rho=value, low=lo, high=hi))
            ax.errorbar(i, value, yerr=[[value - lo], [hi - value]], fmt="o", capsize=4,
                        color=("tab:blue", "tab:orange", "tab:green")[i])
        ax.set_xticks(range(3), ["Unusual model\nactivations", "Distance to five nearest\ntraining examples", "Inverse time\nto collision"])
        ax.set_xlim(-.3, 2.3)
        ax.axhline(0, color="grey", lw=.8)
        ax.set_title(f"{label}\n{int(events.sum())} of {len(events)} starting conditions")
    axes[0].set_ylabel("Spearman rank correlation")
    fig.suptitle("Which scores are associated with collisions in simulated car following?")
    fig.supxlabel("Each observation is one starting condition, scored after 180 training updates.\n"
                  "Positive values mean the outcome is more frequent at higher scores. "
                  "Bars show 95% bootstrap intervals.", fontsize=9)
    fig.savefig(out / "point_safety_correlation.png", dpi=170)
    plt.close(fig)
    write_csv(out / "point_safety_correlation.csv", result)


def plot_distances(out):
    cfg = json.loads(Path("results/pilot-revised/config.json").read_text())
    banks = {key: np.array([(s.gap, s.closing, s.lead_speed) for s in driving.scenarios(
        cfg, "id" if key == "test" else key)]) for key in ("train", "test", "ood")}
    rows = bank_distances(banks)
    write_csv(out / "bank_distances.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), layout="constrained")
    for ax, field, title in zip(axes, ("magnitude_distance_normalized", "mmd_squared"),
                                ("Normalised Magnitude Distance", "Squared maximum mean discrepancy")):
        for comparison, label, style in (
                ("train_vs_train", "Two samples from training", "--"),
                ("train_vs_test", "Training vs same-range test", "-"),
                ("train_vs_ood", "Training vs shifted test", "-"),
                ("test_vs_ood", "Same-range test vs shifted test", ":")):
            scales = sorted({r["t"] for r in rows})
            lo, center, hi = np.array([np.quantile(
                [r[field] for r in rows if r["comparison"] == comparison and r["t"] == t],
                [.1, .5, .9]) for t in scales]).T
            line, = ax.plot(scales, center, "o", linestyle=style, label=label)
            ax.fill_between(scales, lo, hi, color=line.get_color(), alpha=.12)
        ax.set(xscale="log", xlabel="Scale of the similarity measure (t)", title=title)
        ax.set_ylabel("Dataset distance (larger means more different)")
        ax.set_xticks(scales, [str(t) for t in scales])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].legend(fontsize=8)
    fig.suptitle("How different are the training and test starting conditions?")
    fig.supxlabel("The shifted test uses shorter gaps and faster closing speeds. Each comparison uses 64 starts per dataset.\n"
                  "Shading shows the middle 80% of 32 repeated comparisons.", fontsize=9)
    fig.savefig(out / "bank_distances.png", dpi=170)
    plt.close(fig)


def plot_influence(out):
    source = Path("results/passing-balanced")
    design = json.loads((source / "design.json").read_text())
    data = read(source / "demonstrations.csv")
    train = [r for r in data if r["split"] == "train"]
    hazard = [r for r in data if r["split"] == "hazard" and r["hazard_window"] == "True"]

    def tensors(rows):
        return (torch.tensor([json.loads(r["observation"]) for r in rows], dtype=torch.float32),
                torch.tensor([int(r["expert_action"]) for r in rows]))

    x, y = tensors(train)
    hx, hy = tensors(hazard)
    weight = len(y) / (int((y.bincount() > 0).sum()) * y.bincount()[y])
    plt_fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True, layout="constrained")
    all_rows, checks = [], []
    action_names = {value: key for key, value in design["actions"].items()}
    for ax, step in zip(axes, design["checkpoint_steps"], strict=True):
        model = learning.policy(10)
        model[-1] = torch.nn.Linear(64, len(action_names))
        model.load_state_dict(torch.load(source / f"step-{step}.pt", weights_only=True)["model"])
        losses, targets, _ = sample(
            model, lambda m, i: weight[i] * cross_entropy(m(x[i]), y[i], reduction="none"),
            lambda m: -cross_entropy(m(hx), hy), len(x),
            Sampling(.08, 600, .0007, 360, 240, 3, 4, 192), 551)
        point, lo, hi, _ = influence(losses, targets, .08)
        order = np.argsort(point)
        ranks = np.arange(len(order))
        ax.fill_between(ranks, lo[order], hi[order], color="grey", alpha=.22)
        known = (lo > 0) | (hi < 0)
        colours = np.where(lo[order] > 0, "#28795c", np.where(hi[order] < 0, "#a44235", "#8c9295"))
        ax.scatter(ranks, point[order], c=colours, s=12, linewidths=0)
        ax.axhline(0, color="black", lw=.65)
        ax.set(title=f"After {step} training updates\n{(hi < 0).sum()} negative, {(lo > 0).sum()} positive",
               xlabel="Training decisions, ordered by score", xlim=(-8, len(order) + 8))
        i = next(i for i, row in enumerate(train)
                 if row["seed"] == str(design["target_seed"]) and row["step"] == "0")
        rank = int(np.flatnonzero(order == i)[0])
        ax.scatter(rank, point[i], c="black", marker="*", s=65, zorder=5)
        ax.annotate(f"{train[i]['seed']}:0", (rank, point[i]),
                    xytext=((-6, 12) if rank > len(x) / 2 else (6, 12)),
                    textcoords="offset points", ha="right" if rank > len(x) / 2 else "left",
                    fontsize=8)
        checks.append(dict(checkpoint=step, target_diagnostics=diagnostics(targets),
                           positive=int((lo > 0).sum()), negative=int((hi < 0).sum()),
                           interval_crosses_zero=int((~known).sum())))
        for i, row in enumerate(train):
            all_rows.append(dict(checkpoint=step, sample=f"{row['seed']}:{row['step']}",
                                 action=action_names[int(row["expert_action"])], blocked=row["blocked"],
                                 observation=row["observation"], bif=point[i], low=lo[i], high=hi[i]))
    axes[0].set_ylabel("Predicted improvement in test loss\nper unit increase in training weight")
    plt_fig.suptitle("How might reweighting a training decision affect test loss in the passing task?")
    plt_fig.supxlabel("Each dot is one recorded decision. Scores come from a Bayesian influence function (BIF).\n"
                      "Shading shows uncertainty from numerical sampling. The star marks the same decision in both panels.",
                      fontsize=9)
    plt_fig.savefig(out / "signed_training_influence.png", dpi=170)
    plt.close(plt_fig)
    write_csv(out / "signed_training_influence.csv", all_rows)
    write_json(out / "signed_training_influence_diagnostics.json", checks)

    effects = [r for r in read(source / "effects.csv") if r["group"] != "unchanged"]
    for row in effects:
        seed = design["target_seed" if row["group"] == "target" else "random_seed"]
        matching = [r["bif"] for r in all_rows if r["checkpoint"] == int(row["checkpoint"])
                    and r["sample"].split(":")[0] == str(seed)
                    and int(r["sample"].split(":")[1]) < design["window_decisions"]]
        expected = -design["downweight"] * sum(matching)
        if not np.isclose(expected, float(row["predicted_benefit"]), atol=1e-8, rtol=0):
            raise ValueError(f"Row-level influence does not recover the saved group score: {row}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    plot_associations(args.out)
    plot_distances(args.out)
    plot_influence(args.out)
