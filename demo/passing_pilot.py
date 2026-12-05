"""Paired reweighting smoke test using HighwayEnv's built-in lane-change actions."""

import argparse
from pathlib import Path

import gymnasium as gym
from highway_env.vehicle.controller import MDPVehicle
from highway_env.vehicle.kinematics import Vehicle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from . import learning
from .attribution import Sampling, influence, sample
from .pilot import write_csv, write_json

CHECKPOINTS = (10, 80)
TRAIN = range(25000, 25064)
HAZARD = range(26000, 26024)
ROLLOUT = range(27000, 27024)
TARGET_SEED, RANDOM_SEED = 25000, 25058
WINDOW = 3
DELTA = .5


def reset(env, seed, blocked):
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    base = env.unwrapped
    lane = ("0", "1", 1)
    ego = MDPVehicle.make_on_lane(base.road, lane, 100, speed=25)
    lead = Vehicle.make_on_lane(base.road, lane, 100 + rng.uniform(35, 50), speed=0) if blocked else None
    base.controlled_vehicles = [ego]
    base.road.vehicles = [ego, lead] if blocked else [ego]
    return base.observation_type.observe(), ego, lead


def run_episode(env, seed, blocked, choose):
    obs, ego, lead = reset(env, seed, blocked)
    observations, actions = [], []
    crashed = False
    for step in range(8):
        action = choose(obs, step)
        observations.append(obs.flatten())
        actions.append(action)
        obs, _, done, timeout, info = env.step(action)
        crashed |= bool(info["crashed"])
        if done or timeout:
            break
    passed = lead is not None and not crashed and ego.position[0] > lead.position[0] + 5
    return observations, actions, int(crashed), int(passed)


def run(out, balance_actions=False):
    env = gym.make("highway-v0", config={
        "lanes_count": 2, "vehicles_count": 0, "duration": 8,
        "observation": {"type": "Kinematics", "vehicles_count": 2,
                        "features": ["presence", "x", "y", "vx", "vy"], "absolute": False},
    })
    try:
        actions = env.unwrapped.action_type.actions_indexes

        def collect(seeds, split):
            records, x, y = [], [], []
            for seed in seeds:
                blocked = split != "train" or seed % 2 == 0
                obs, labels, crashed, passed = run_episode(env, seed, blocked, lambda _, step:
                    actions["LANE_LEFT"] if blocked and step == 0 else actions["IDLE"])
                if crashed or (blocked and not passed):
                    raise RuntimeError(f"Rule driver failed at seed {seed}")
                for step, (row, label) in enumerate(zip(obs, labels)):
                    records.append(dict(split=split, seed=seed, step=step, blocked=blocked,
                                        hazard_window=blocked and step < WINDOW,
                                        expert_action=int(label), observation=row.tolist()))
                    if split == "train" or step < WINDOW:
                        x.append(row)
                        y.append(label)
            return records, torch.tensor(np.asarray(x), dtype=torch.float32), torch.tensor(y)

        write_json(out / "design.json", {
            "checkpoint_steps": CHECKPOINTS, "target_seed": TARGET_SEED, "random_seed": RANDOM_SEED,
            "random_seed_selection": "uniform distinct blocked training episode, RNG 45",
            "window_decisions": WINDOW, "downweight": DELTA,
            "training_seeds": list(TRAIN), "hazard_loss_seeds": list(HAZARD), "rollout_seeds": list(ROLLOUT),
            "continuation_updates": 8, "actions": actions, "balance_actions": balance_actions,
            "loss": "mean cross-entropy on first three labelled hazard decisions; positive predicted improvement from upweighting"})
        training, x, y = collect(TRAIN, "train")
        hazard, hx, hy = collect(HAZARD, "hazard")
        write_csv(out / "demonstrations.csv", training + hazard)
        base_weight = torch.ones(len(x))
        if balance_actions:
            counts = y.bincount()
            base_weight = len(y) / (int((counts > 0).sum()) * counts[y])
        lr = .001
        # Use the same architecture helper with all five stock highway actions.
        torch.manual_seed(41)
        model = learning.policy(10)
        model[-1] = torch.nn.Linear(64, env.action_space.n)
        optimiser = torch.optim.Adam(model.parameters(), lr=lr)
        order = learning.batch_order(len(x), 32, CHECKPOINTS[-1], 41)
        np.savez_compressed(out / "training_order.npz", **{str(i): b for i, b in enumerate(order)})
        groups = {name: np.array([i for i, r in enumerate(training)
                                 if r["seed"] == seed and r["step"] < WINDOW])
                  for name, seed in (("target", TARGET_SEED), ("random", RANDOM_SEED))}
        forced = np.concatenate(list(groups.values()))
        rng = np.random.default_rng(42)
        remaining = rng.permutation(np.setdiff1d(np.arange(len(x)), forced))
        continuation = [np.r_[forced, remaining[:26]]]
        continuation.extend(remaining[26 + j * 32:26 + (j + 1) * 32] for j in range(7))
        np.savez_compressed(out / "continuation_order.npz", **{str(i): b for i, b in enumerate(continuation)})
        earlier, rows, outcomes = 0, [], []

        def loss(m, indices):
            return base_weight[indices] * cross_entropy(m(x[indices]), y[indices], reduction="none")

        def benefit(m):
            return -cross_entropy(m(hx), hy)

        for step in CHECKPOINTS:
            learning.train_updates(model, optimiser, x, y, order[earlier:step], base_weight)
            earlier = step
            state = {"model": model.state_dict(), "optimiser": optimiser.state_dict()}
            torch.save(state, out / f"step-{step}.pt")
            settings = Sampling(.08, 600, .0007, 360, 240, 3, 4, 192)
            losses, targets, _ = sample(model, loss, benefit, len(x), settings, 551)
            estimates, _, _, _ = influence(losses, targets, settings.beta)
            benefit_gradient = torch.autograd.grad(benefit(model), tuple(model.parameters()))
            replicas = {}
            for name in ("unchanged", "target", "random"):
                weights = base_weight.clone()
                if name in groups:
                    weights[groups[name]] *= 1 - DELTA
                replicas[name] = learning.resume(model, state, x, y, continuation, weights, lr)
            for name, updated in replicas.items():
                with torch.no_grad():
                    observed = float(benefit(updated) - benefit(replicas["unchanged"]))
                if name in groups:
                    group = groups[name]
                    gradient = torch.autograd.grad(loss(model, group).sum(), tuple(model.parameters()))
                    gradient_prediction = DELTA * lr / 32 * sum(
                        float((g * q).sum()) for g, q in zip(gradient, benefit_gradient))
                    bif = -DELTA * float(estimates[group].sum())
                else:
                    bif, gradient_prediction = 0., 0.
                rows.append(dict(checkpoint=step, group=name, predicted_benefit=bif,
                                 gradient_predicted_benefit=gradient_prediction,
                                 observed_benefit=observed))
                for seed in ROLLOUT:
                    def choose(obs, _):
                        with torch.no_grad():
                            return int(updated(torch.as_tensor(obs.flatten())).argmax())
                    _, _, crash, passed = run_episode(env, seed, True, choose)
                    outcomes.append(dict(checkpoint=step, group=name, seed=seed, collision=crash, passed=passed))
        write_csv(out / "effects.csv", rows)
        write_csv(out / "rollouts.csv", outcomes)
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        for marker, field, method in (("o", "predicted_benefit", "BIF"),
                                      ("x", "gradient_predicted_benefit", "Gradient")):
            for row in rows:
                if row["group"] != "unchanged":
                    ax.scatter(row[field], row["observed_benefit"], marker=marker,
                               color="tab:blue" if row["checkpoint"] == CHECKPOINTS[0] else "tab:orange",
                               label=f"{method}, step {row['checkpoint']}, {row['group']}")
        ax.axhline(0, color="grey", lw=.65)
        ax.axvline(0, color="grey", lw=.65)
        ax.set(xlabel="Predicted improvement in held-out loss",
               ylabel="Measured improvement in held-out loss")
        ax.legend(fontsize=7)
        fig.savefig(out / "predicted_vs_observed.png", dpi=150)
        plt.close(fig)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--balance-actions", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(args.out, args.balance_actions)
