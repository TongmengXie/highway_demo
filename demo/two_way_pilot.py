"""Compare a flat MLP and vehicle attention on stock TwoWay overtaking episodes."""

import argparse
from pathlib import Path

import gymnasium as gym
import highway_env  # Registers environments.
import numpy as np
import torch
from torch import nn

from . import learning
from .pilot import write_csv, write_json

TRAIN = range(128)
TEST = range(2000, 2048)
HORIZON = 12
CHOOSE_PASS_AT = (None, 0, 2, 4)
UPDATES = 350
FEATURES = ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"]


class VehicleAttention(nn.Module):
    """Attend from the ego vehicle to the visible vehicles, including ego."""

    def __init__(self, feature_count, actions):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(feature_count, 64), nn.ReLU(), nn.Linear(64, 64))
        self.attention = nn.MultiheadAttention(64, num_heads=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, actions))

    def forward(self, x):
        vehicle = self.embed(x)
        ego = vehicle[:, :1]
        context, _ = self.attention(ego, vehicle, vehicle, key_padding_mask=x[:, :, 0] < .5,
                                    need_weights=False)
        return self.head(torch.cat((ego[:, 0], context[:, 0]), dim=1))


def initial_lead(base):
    ego = base.vehicle
    return min((v for v in base.road.vehicles if v is not ego and v.heading > -1
                and v.heading < 1 and v.position[0] > ego.position[0]),
               key=lambda v: v.position[0], default=None)


def episode(env, seed, choose):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    ego = base.vehicle
    lead = initial_lead(base)
    x, y = [], []
    crashed = False
    start = ego.position[0]
    for step in range(HORIZON):
        action = choose(base, lead, obs, step)
        x.append(obs)
        y.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        crashed |= bool(info["crashed"])
        if terminated or truncated:
            break
    completed_pass = (not crashed and lead is not None and
                      ego.position[0] > lead.position[0] + 8 and ego.lane_index == ("a", "b", 1))
    return dict(seed=seed, collision=int(crashed), passed=int(completed_pass),
                progress=float(ego.position[0] - start), steps=len(x)), x, y


def scripted_action(base, lead, _, step, try_at):
    ego = base.vehicle
    actions = base.action_type.actions_indexes
    if try_at == step and lead is not None and ego.target_lane_index == ("a", "b", 1):
        return actions["LANE_LEFT"]
    if ego.target_lane_index == ("a", "b", 0):
        right_traffic = [v.position[0] - ego.position[0] for v in base.road.vehicles
                         if v is not ego and v.lane_index == ("a", "b", 1)]
        cleared = lead is not None and ego.position[0] > lead.position[0] + 8
        if cleared and all(d < -8 or d > 16 for d in right_traffic):
            return actions["LANE_RIGHT"]
        return actions["FASTER"]
    nearby = initial_lead(base)
    if nearby is not None:
        gap = nearby.position[0] - ego.position[0]
        if gap < 12 or (gap < 27 and ego.speed - nearby.speed > 1.5):
            return actions["SLOWER"]
        if gap <= 32:
            return actions["IDLE"]
    return actions["FASTER"] if ego.speed < 27 else actions["IDLE"]


def teacher(env, seed):
    candidates = []
    for attempt in CHOOSE_PASS_AT:
        result, x, y = episode(env, seed, lambda base, lead, obs, step:
                               scripted_action(base, lead, obs, step, attempt))
        result["try_pass_at"] = attempt
        candidates.append((result, x, y))
    return max(candidates, key=lambda a: (-a[0]["collision"], a[0]["passed"], a[0]["progress"]))


def run(out):
    env = gym.make("two-way-v0", config={
        "observation": {"type": "Kinematics", "vehicles_count": 6, "features": FEATURES,
                        "absolute": False, "order": "sorted"}})
    try:
        write_json(out / "design.json", {
            "environment": "two-way-v0", "version": "1.10.2", "horizon": HORIZON,
            "native_road_vehicles_actions": True,
            "observation": dict(type="Kinematics", vehicles=6, features=FEATURES),
            "train_seeds": list(TRAIN), "test_seeds": list(TEST), "updates": UPDATES,
            "teacher": "Choose the best of four scripted rollouts per seed by avoiding collision, "
                       "completing a pass, then maximising progress.",
            "learner": "Both models use action-balanced cross-entropy on the same fixed demonstrations.",
            "success": "Collision-free, returned to right lane, and eight metres ahead of the initial lead",
            "model_notes": "Flat MLP with 64–64 hidden layers versus 64-wide, two-head ego attention.",
            "training_seed": 41})
        demo_x, demo_y, rows = [], [], []
        for split, seeds in (("train", TRAIN), ("test", TEST)):
            for seed in seeds:
                result, x, y = teacher(env, seed)
                rows.append(dict(model="scripted_teacher", split=split, **result))
                if split == "train" and not result["collision"]:
                    demo_x.extend(x)
                    demo_y.extend(y)
        np.savez_compressed(out / "demonstrations.npz", observations=demo_x, actions=demo_y)
        x = torch.tensor(np.asarray(demo_x), dtype=torch.float32)
        y = torch.tensor(demo_y)
        actions = env.action_space.n
        counts = y.bincount(minlength=actions)
        weights = len(y) / (int((counts > 0).sum()) * counts[y])
        order = learning.batch_order(len(x), 64, UPDATES, 41)
        np.savez_compressed(out / "order.npz", **{str(i): b for i, b in enumerate(order)})
        metadata = {}
        for name in ("mlp", "vehicle_attention"):
            torch.manual_seed(41)
            if name == "mlp":
                network = learning.policy(int(np.prod(x.shape[1:])))
                network[-1] = nn.Linear(64, actions)
                model = nn.Sequential(nn.Flatten(start_dim=1), network)
            else:
                model = VehicleAttention(x.shape[-1], actions)
            optimiser = torch.optim.Adam(model.parameters(), lr=.001)
            learning.train_updates(model, optimiser, x, y, order, weights)
            model.eval()
            torch.save(model.state_dict(), out / f"{name}.pt")
            metadata[name] = sum(p.numel() for p in model.parameters())

            def choose(_, __, obs, ___):
                with torch.no_grad():
                    return int(model(torch.tensor(obs[None], dtype=torch.float32)).argmax())

            for seed in TEST:
                result, _, _ = episode(env, seed, choose)
                rows.append(dict(model=name, split="test", **result, try_pass_at=None))
        write_csv(out / "episodes.csv", rows)
        write_json(out / "summary.json", {
            "train_examples": len(x), "action_counts": counts.tolist(), "trainable_parameters": metadata,
            "test": {name: {
                "n": len(subset), "collisions": sum(r["collision"] for r in subset),
                "passes": sum(r["passed"] for r in subset),
                "mean_progress": float(np.mean([r["progress"] for r in subset]))}
                for name in ("scripted_teacher", "mlp", "vehicle_attention")
                for subset in [[r for r in rows if r["model"] == name and r["split"] == "test"]]}
        })
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    run(args.out)
