"""Controlled HighwayEnv scenarios and safety observables."""

from dataclasses import dataclass
from itertools import combinations

import gymnasium as gym
import highway_env  # Registers the HighwayEnv Gymnasium environments.
import numpy as np

POLICY_HZ = 4
ACCELERATIONS = (-6.0, 0.0, 2.4)
ARMS = {"clean": None, "correlated": 0.9, "uncorrelated": 0.5}


@dataclass(frozen=True)
class Scenario:
    seed: int
    gap: float
    closing: float
    lead_speed: float


def scenarios(config, split):
    ranges = config["ood_ranges"] if split in {"hazard", "ood"} else config["id_ranges"]
    start = config["seed_start"][split]
    result = []
    for seed in range(start, start + config["episodes"][split]):
        rng = np.random.default_rng(seed)
        result.append(Scenario(seed, rng.uniform(*ranges["gap"]),
                               rng.uniform(*ranges["closing"]),
                               rng.uniform(*config["lead_speed"])))
    return result


class Following:
    def __init__(self, duration):
        self.env = gym.make("highway-v0", config={
            "lanes_count": 1, "vehicles_count": 1, "duration": duration,
            "offroad_terminal": False,
            "policy_frequency": POLICY_HZ, "simulation_frequency": 16,
            "action": {"type": "ContinuousAction", "longitudinal": True,
                       "lateral": False, "acceleration_range": [-6, 6],
                       "speed_range": [0, 45]},
            "observation": {"type": "Kinematics", "vehicles_count": 2,
                            "features": ["presence", "x", "y", "vx", "vy"],
                            "absolute": False, "normalize": False, "order": "sorted"},
        })
        self.base = self.env.unwrapped

    def reset(self, scenario):
        self.env.reset(seed=scenario.seed)
        self.ego = self.base.vehicle
        lane = self.ego.lane
        self.ego.position = lane.position(100, 0)
        self.ego.speed = scenario.lead_speed + scenario.closing
        # Script the lead with the stock kinematic vehicle and zero acceleration.
        self.lead = type(self.ego)(self.base.road, lane.position(100 + scenario.gap, 0),
                                   self.ego.heading, scenario.lead_speed)
        self.base.road.vehicles = [self.ego, self.lead]
        self.step_number = 0
        self.collision = False
        return self.observe()

    def observe(self):
        # Fixed row order, ego then lead. Ego speed is in the road frame.
        delta = self.lead.position - self.ego.position
        dv = self.lead.velocity - self.ego.velocity
        return np.array([1, 0, 0, *self.ego.velocity, 1, *delta, *dv], dtype=np.float64)

    def advance(self, action):
        command = np.array([ACCELERATIONS[action] / 6], dtype=np.float32)
        _, _, terminated, truncated, info = self.env.step(command)
        self.step_number += 1
        self.collision |= bool(info["crashed"])
        return terminated or truncated, bool(truncated)

    def close(self):
        self.env.close()


def expert(raw):
    speed, gap, relative_speed = raw[3], raw[6], raw[8]
    closing = max(0.0, -relative_speed)
    stopping_gap = 5.7 + closing ** 2 / 12 + closing * 0.36
    if gap < max(stopping_gap, 8.0 + 1.1 * closing):
        return 0
    if speed < 28 and gap > 13 + 1.8 * closing and gap > stopping_gap + 4:
        return 2
    return 1


def nuisance_u(seed, step):
    return np.random.default_rng([seed, step, 913]).random()


def add_nuisance(x, label, u, alignment):
    if alignment is None:
        return x
    bit = np.where(u < alignment, np.asarray(label) == 0, np.asarray(label) != 0)
    return np.concatenate([x, np.asarray(bit)[..., None]], axis=-1)


def collect(config):
    sim = Following(config["duration"])
    records = {key: [] for key in ("sample_id", "episode_id", "step", "seed", "scenario",
                                    "state", "raw", "label", "u")}
    train = scenarios(config, "train")
    hazard = scenarios(config, "hazard")
    id_bank = scenarios(config, "id")
    ood_bank = scenarios(config, "ood")
    banks = [set(scene.seed for scene in bank) for bank in (train, hazard, id_bank, ood_bank)]
    if any(left & right for left, right in combinations(banks, 2)):
        raise ValueError("Scenario seed banks overlap")
    expert_train = []
    try:
        for scene in train:
            raw = sim.reset(scene)
            speeds = []
            while True:
                step = sim.step_number
                action = expert(raw)
                values = (f"{scene.seed}:{step}", f"episode-{scene.seed}", step, scene.seed,
                          [scene.gap, scene.closing, scene.lead_speed],
                          [*sim.ego.position, *sim.lead.position, sim.ego.speed, sim.lead.speed],
                          raw, action, nuisance_u(scene.seed, step))
                for key, value in zip(records, values, strict=True):
                    records[key].append(value)
                done, timeout = sim.advance(action)
                speeds.append(sim.ego.speed)
                if done:
                    break
                raw = sim.observe()
            expert_train.append([scene.seed, int(sim.collision), int(timeout),
                                 sim.ego.position[0] - 100, float(np.mean(speeds))])
        data = {key: np.asarray(values) for key, values in records.items()}
        mean, scale = data["raw"].mean(axis=0), data["raw"].std(axis=0)
        data["mean"], data["scale"] = mean, np.where(scale > 1e-8, scale, 1)
        data["x"] = (data["raw"] - data["mean"]) / data["scale"]
        for arm, alignment in ARMS.items():
            data[f"x_{arm}"] = add_nuisance(data["x"], data["label"], data["u"], alignment)
        data["expert_train"] = np.asarray(expert_train)
        bank_rows = {}
        for split, bank in (("hazard", hazard), ("id", id_bank), ("ood", ood_bank)):
            bank_rows[split] = np.asarray([sim.reset(scene) for scene in bank])
        canonical = set(zip(map(tuple, data["raw"]), data["label"]))
        for split, rows in bank_rows.items():
            keys = {(tuple(row), expert(row)) for row in rows}
            if canonical & keys:
                raise ValueError(f"Canonical observation/label duplicate in {split}")
            canonical.update(keys)
        safe = []
        for scene in hazard:
            checks = []
            for first_action in range(3):
                sim.reset(scene)
                for step in range(config["proxy_steps"]):
                    action = first_action if step == 0 else expert(sim.observe())
                    done, _ = sim.advance(action)
                    if done:
                        break
                checks.append(not sim.collision)
            safe.append(checks)
        hazard_raw = bank_rows["hazard"]
        data.update(hazard_raw=hazard_raw, hazard_safe=np.asarray(safe),
                    hazard_seed=np.array([scene.seed for scene in hazard]),
                    hazard_y=np.array([expert(row) for row in hazard_raw]),
                    hazard_u=np.array([nuisance_u(scene.seed, 0) for scene in hazard]))
        for split, rows in bank_rows.items():
            data[f"{split}_initial_raw"] = rows
        return data
    finally:
        sim.close()


def evaluate(config, bank, choose):
    sim = Following(config["duration"])
    rows = []
    try:
        for scene in bank:
            raw = sim.reset(scene)
            speeds = []
            while True:
                action = choose(raw, scene.seed, sim.step_number)
                done, truncated = sim.advance(action)
                speeds.append(sim.ego.speed)
                if done:
                    break
                raw = sim.observe()
            rows.append({"seed": scene.seed, "gap": scene.gap, "closing": scene.closing,
                         "lead_speed": scene.lead_speed, "collision": int(sim.collision),
                         "timeout": int(truncated), "steps": len(speeds),
                         "progress": float(sim.ego.position[0] - 100),
                         "speed": float(np.mean(speeds))})
    finally:
        sim.close()
    return rows
