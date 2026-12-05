"""Exploratory coverage and failure audit of the saved HighwayEnv pilot."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
import torch

from . import driving, learning
from .pilot import write_csv, write_json
from .summaries import read


def commonality(on, counts, predicted):
    weights = counts[predicted]
    return (on * weights).sum(axis=1) / weights.sum(axis=1)


def auc(score, outcome):
    n = int(outcome.sum())
    if not 0 < n < len(outcome):
        return None
    return float((rankdata(score)[outcome].sum() - n * (n + 1) / 2) / (n * (len(score) - n)))


def bank_distances(banks):
    rng = np.random.default_rng(59)
    train = banks["train"]
    center, scale = train.mean(0), train.std(0)
    banks = {key: (value - center) / scale for key, value in banks.items()}
    rows = []
    for trial in range(32):
        order = rng.permutation(len(train))
        reference, null = banks["train"][order[:64]], banks["train"][order[64:128]]
        train_draw = reference
        for name, reference, bank in (
                ("train_vs_train", train_draw, null),
                ("train_vs_test", train_draw, banks["test"]),
                ("train_vs_ood", train_draw, banks["ood"]),
                ("test_vs_ood", banks["test"], banks["ood"])):
            target = bank[rng.choice(len(bank), 64, replace=False)]
            joined = np.vstack([reference, target])
            assert len(np.unique(joined, axis=0)) == len(joined)
            d = cdist(joined, joined)
            for t in (0.25, 0.5, 1.0, 2.0):
                k = np.exp(-t * d)
                a, b = k[:64, :64], k[64:, 64:]
                mag = solve(k, np.ones(128), assume_a="pos").sum()
                parts = sum(solve(block, np.ones(64), assume_a="pos").sum() for block in (a, b))
                rows.append(dict(trial=trial, comparison=name, t=t,
                                 magnitude_distance_normalized=float((2 * mag - parts) / mag),
                                 mmd_squared=float(a.mean() + b.mean() - 2 * k[:64, 64:].mean())))
    return rows


def native_smoke():
    rows = []
    for name in ("highway-v0", "merge-v0"):
        env = gym.make(name)
        try:
            for action_name in ("IDLE", "FASTER"):
                for seed in range(12):
                    obs, _ = env.reset(seed=seed)
                    action = env.unwrapped.action_type.actions_indexes[action_name]
                    start = env.unwrapped.vehicle.position[0]
                    crashed = False
                    for step in range(40):
                        _, _, done, timeout, info = env.step(action)
                        crashed |= bool(info["crashed"])
                        if done or timeout:
                            break
                    rows.append(dict(environment=name, action=action_name, seed=seed,
                                     observation_shape=str(obs.shape), collision=int(crashed),
                                     terminated=done, truncated=timeout, steps=step + 1,
                                     progress=float(env.unwrapped.vehicle.position[0] - start)))
        finally:
            env.close()
    return rows


def passing_smoke():
    """Known-solvable stopped-lead case using the stock two-lane road and actions."""
    from .passing_pilot import run_episode

    env = gym.make("highway-v0", config={"lanes_count": 2, "vehicles_count": 0, "duration": 8})
    rows = []
    try:
        for seed in range(12):
            gap = np.random.default_rng(seed).uniform(35, 50)
            for lane_change in (False, True):
                first = "LANE_LEFT" if lane_change else "IDLE"

                def choose(_, step):
                    name = first if step == 0 else "IDLE"
                    return env.unwrapped.action_type.actions_indexes[name]

                observations, _, crashed, passed = run_episode(env, seed, True, choose)
                rows.append(dict(seed=seed, gap=gap, first_action=first,
                                 collision=crashed, passed=passed, steps=len(observations)))
    finally:
        env.close()
    return rows


def replay_example(cfg, data):
    scene = driving.scenarios(cfg, "train")[0]
    ids = np.flatnonzero(data["seed"] == scene.seed)
    sim = driving.Following(cfg["duration"])
    rows = []
    try:
        raw = sim.reset(scene)
        for i in ids:
            np.testing.assert_array_equal(raw, data["raw"][i])
            action = driving.expert(raw)
            assert action == data["label"][i]
            rows.append(dict(sample_id=data["sample_id"][i], time=sim.step_number / driving.POLICY_HZ,
                             gap=raw[6], closing=-raw[8], lead_speed=sim.lead.speed, ego_speed=raw[3],
                             raw=raw.tolist(), action=("brake", "coast", "accelerate")[action]))
            done, _ = sim.advance(action)
            raw = sim.observe()
        assert done
    finally:
        sim.close()
    return rows


def audit(source, output):
    cfg = json.loads((source / "config.json").read_text())
    with np.load(source / "dataset.npz") as file:
        data = dict(file)
    train_raw, seed = data["raw"], data["seed"]
    physical = [3, 6, 8]
    scale = train_raw[:, physical].std(0)
    banks = {"train": train_raw, "test": data["id_initial_raw"], "ood": data["ood_initial_raw"],
             "hazard": data["hazard_raw"]}
    keys = {"train": seed, "test": [s.seed for s in driving.scenarios(cfg, "id")],
            "ood": [s.seed for s in driving.scenarios(cfg, "ood")], "hazard": data["hazard_seed"]}
    training_order = np.flatnonzero(data["step"] == 0)
    expert_collision = {int(row[0]): bool(row[1]) for row in data["expert_train"]}
    scores, comparisons = [], []
    registered = {(int(r["step"]), r["split"], int(r["seed"])): int(r["collision"])
                  for r in read(source / "episodes.csv") if r["model"] == "clean"}
    for checkpoint in (180, 600):
        model, _ = learning.load(source / "clean", checkpoint, 10)
        model.eval()
        with torch.no_grad():
            x = torch.tensor(data["x"], dtype=torch.float32)
            on = (model[:-1](x).numpy() > 0).astype(float)
        counts = np.stack([on[data["label"] == label].sum(axis=0) for label in range(3)])
        by_bank = {}
        for split, raw in banks.items():
            with torch.no_grad():
                x = torch.tensor((raw - data["mean"]) / data["scale"], dtype=torch.float32)
                hidden = model[:-1](x)
                prediction = model[-1](hidden).argmax(-1).numpy()
                active = (hidden.numpy() > 0).astype(float)
            common = commonality(active, counts, prediction)
            dist = cdist(raw[:, physical] / scale, train_raw[:, physical] / scale)
            if split == "train":
                dist[seed[:, None] == seed[None, :]] = np.inf
            knn = np.partition(dist, 4, axis=1)[:, :5].mean(axis=1)
            by_bank[split] = common, knn
            ccut = np.quantile(by_bank["train"][0][training_order], .1)
            kcut = np.quantile(by_bank["train"][1][training_order], .9)
            outcomes = {"train": ("expert_collision", np.array([expert_collision[i] for i in seed])),
                        "hazard": ("action_matters", np.ptp(data["hazard_safe"].astype(int), axis=1) > 0)}
            if split in ("test", "ood"):
                kind = "id" if split == "test" else split
                outcomes[split] = ("learner_collision", np.array(
                    [registered[checkpoint, kind, i] for i in keys[split]], dtype=bool))
            name, outcome = outcomes[split]
            initial = training_order if split == "train" else np.arange(len(raw))
            for metric, values, unusual in (("commonality", common, common <= ccut),
                                            ("knn_distance", knn, knn >= kcut)):
                comparisons.append(dict(checkpoint=checkpoint, bank=split, metric=metric,
                                        n=len(initial), median=float(np.median(values[initial])),
                                        rare=int(unusual[initial].sum()), outcome=name,
                                        outcomes=int(outcome[initial].sum()),
                                        rare_and_outcome=int((unusual & outcome)[initial].sum()),
                                        outcome_auc=auc((-values if metric == "commonality" else values)[initial],
                                                        outcome[initial]),
                                        threshold=float(ccut if metric == "commonality" else kcut)))
            for i, episode in enumerate(keys[split]):
                scores.append(dict(checkpoint=checkpoint, bank=split, seed=episode,
                                   step=int(data["step"][i]) if split == "train" else 0,
                                   gap=raw[i, 6], closing=-raw[i, 8], ego_speed=raw[i, 3],
                                   label=int(data["label"][i]) if split == "train" else driving.expert(raw[i]),
                                   predicted=int(prediction[i]), commonality=common[i], knn_distance=knn[i],
                                   low_commonality=int(common[i] <= ccut), large_knn=int(knn[i] >= kcut),
                                   outcome=name, outcome_present=int(outcome[i])))
    write_csv(output / "scores.csv", scores)
    write_csv(output / "overlap.csv", comparisons)
    initial = {split: np.array([(s.gap, s.closing, s.lead_speed)
                                for s in driving.scenarios(cfg, "id" if split == "test" else split)])
               for split in ("train", "test", "ood")}
    distances = bank_distances(initial)
    write_csv(output / "dataset_distances.csv", distances)
    write_csv(output / "example_replay.csv", replay_example(cfg, data))
    write_csv(output / "passing_smoke.csv", passing_smoke())
    write_csv(output / "upstream_smoke.csv", native_smoke())
    write_json(output / "method.json", {
        "source": str(source), "checkpoints": [180, 600],
        "commonality": "Paterson et al. equations 2–3, positive penultimate ReLU, predicted class at scoring",
        "commonality_reference": "in-sample activations and true scripted labels from all training rows",
        "threshold": "10th percentile of training episode-start commonality or 90th of start-state kNN distance, inclusive",
        "independence_unit": "episode start for all summary comparisons, complete train-frame scores also retained",
        "knn": "mean five closest train frames in train-standardised ego speed, gap and relative speed, exclude same episode",
        "outcomes": "archived episode collision at the scored checkpoint, or action-dependent collision mask on hazard bank",
        "dataset_distances": "64 start states per set, 32 subsamples; train-standardised initial gap, closing and lead speed",
        "scope": "exploratory measurement check, separate from the BIF experiment"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/pilot-revised"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    audit(args.source, args.out)
