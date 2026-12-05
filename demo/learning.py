"""Fixed-data behavioural cloning and matched training continuation."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def policy(width):
    return nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Linear(64, 3))


def batch_order(size, batch, steps, seed):
    rng = np.random.default_rng(seed)
    order = []
    while len(order) < steps:
        permutation = rng.permutation(size)
        order.extend(permutation[start:start + batch] for start in range(0, size, batch))
    return order[:steps]


def train_updates(model, optimiser, x, y, order, weights):
    for indices in order:
        optimiser.zero_grad(set_to_none=True)
        losses = F.cross_entropy(model(x[indices]), y[indices], reduction="none")
        (losses * weights[indices]).mean().backward()
        optimiser.step()


def train(config, x, y, path):
    torch.manual_seed(config["seed"])
    model = policy(x.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=config["lr"])
    order = batch_order(len(x), config["batch"], max(config["checkpoints"]), config["seed"])
    np.savez_compressed(path / "minibatches.npz", **{str(i): batch for i, batch in enumerate(order)})
    previous = 0
    for step in config["checkpoints"]:
        train_updates(model, optimiser, x, y, order[previous:step], torch.ones(len(x)))
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                    "step": step, "seed": config["seed"]}, path / f"step-{step}.pt")
        previous = step


def load(path, step, width):
    model = policy(width)
    checkpoint = torch.load(path / f"step-{step}.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def resume(model, checkpoint, x, y, order, weights, lr):
    replica = deepcopy(model)
    optimiser = torch.optim.Adam(replica.parameters(), lr=lr)
    optimiser.load_state_dict(deepcopy(checkpoint["optimiser"]))
    train_updates(replica, optimiser, x, y, order, weights)
    return replica
