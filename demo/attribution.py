"""Checkpoint-local posterior sampling for any differentiable training loss."""

from copy import deepcopy
from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.stats import t
import torch


@dataclass(frozen=True)
class Sampling:
    beta: float
    gamma: float
    step: float
    burn: int
    draws: int
    thin: int
    chains: int
    batch: int


def sample(checkpoint, loss, observable, size, settings, seed, perturb=None):
    """Call loss(model, indices) for per-row losses and observable(model) for a scalar.

    perturb is a pair of sample indices and a scalar additive weight per index.
    Reusing the seed couples the minibatch and Gaussian streams across tilts.
    """
    s = settings
    if min(s.beta, s.gamma, s.step, s.thin, s.batch) <= 0 or s.chains < 2 or s.draws < 4:
        raise ValueError("Invalid SGLD settings")
    model = deepcopy(checkpoint).eval()
    params = tuple(model.parameters())
    centres = [p.detach().clone() for p in params]
    indices = torch.arange(size)
    losses = np.empty((s.chains, s.draws, size))
    targets = np.empty((s.chains, s.draws))
    distances = np.empty_like(targets)
    for chain in range(s.chains):
        rng = torch.Generator().manual_seed(seed + chain)
        with torch.no_grad():
            for parameter, centre in zip(params, centres):
                parameter.copy_(centre)
        for step in range(s.burn + (s.draws - 1) * s.thin + 1):
            if step >= s.burn and (step - s.burn) % s.thin == 0:
                draw = (step - s.burn) // s.thin
                with torch.no_grad():
                    losses[chain, draw] = loss(model, indices).numpy()
                    targets[chain, draw] = observable(model).item()
                    distances[chain, draw] = sqrt(sum((p - c).square().sum().item()
                                                      for p, c in zip(params, centres)))
            if step >= s.burn + (s.draws - 1) * s.thin:
                break
            batch = indices if s.batch >= size else torch.randint(size, (s.batch,), generator=rng)
            potential = s.beta * size * loss(model, batch).mean()
            if perturb is not None:
                rows, delta = perturb
                potential = potential + s.beta * delta * loss(model, rows).sum()
            gradients = torch.autograd.grad(potential, params)
            with torch.no_grad():
                for p, centre, gradient in zip(params, centres, gradients):
                    noise = torch.randn(p.shape, generator=rng, dtype=p.dtype)
                    p.add_(gradient + s.gamma * (p - centre), alpha=-s.step / 2)
                    p.add_(noise, alpha=sqrt(s.step))
    if not (np.isfinite(losses).all() and np.isfinite(targets).all() and np.isfinite(distances).all()):
        raise FloatingPointError("Non-finite SGLD draws")
    return losses, targets, distances


def diagnostics(values):
    """Split R-hat and initial-positive-pair autocorrelation ESS."""
    half = values.shape[1] // 2
    split = np.concatenate([values[:, :half], values[:, -half:]])
    within = split.var(axis=1, ddof=1).mean()
    total = (half - 1) / half * within + split.mean(axis=1).var(ddof=1)
    if within == 0:
        return {"rhat": None, "ess": None}
    centered = split - split.mean(axis=1, keepdims=True)
    acov = np.array([(centered[:, :half - lag] * centered[:, lag:]).sum(axis=1).mean() / half
                     for lag in range(half)])
    rho = 1 - (within - acov) / total
    pairs = rho[:half - half % 2].reshape(-1, 2).sum(axis=1)
    first_nonpositive = np.flatnonzero(pairs <= 0)
    stop = first_nonpositive[0] if first_nonpositive.size else len(pairs)
    tau = max(1.0, -1 + 2 * np.minimum.accumulate(pairs[:stop]).sum())
    return {"rhat": float(sqrt(total / within)), "ess": float(split.size / tau)}


def interval(values):
    mean = values.mean(axis=0)
    radius = t.ppf(0.975, len(values) - 1) * values.std(axis=0, ddof=1) / sqrt(len(values))
    return mean, mean - radius, mean + radius


def influence(losses, targets, beta):
    if losses.shape[:2] != targets.shape:
        raise ValueError("Expected matched chain and draw dimensions")
    chain_count, draw_count = targets.shape
    flat_loss = losses.reshape(chain_count * draw_count, -1)
    flat_target = targets.ravel()
    total = -beta * ((flat_target - flat_target.mean()) @ flat_loss) / (len(flat_target) - 1)
    within = -beta * np.einsum("ct,ctn->cn", targets - targets.mean(axis=1, keepdims=True),
                              losses - losses.mean(axis=1, keepdims=True)) / (draw_count - 1)
    mean, low, high = interval(within)
    # Centre Monte Carlo intervals on the pooled covariance and retain between-chain shift.
    radius = high - mean + np.abs(total - mean)
    return total, total - radius, total + radius, within


def e0():
    """Quadrature reference with a one-parameter Bernoulli model and asymmetric labels."""
    class Scalar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.tensor(0.4, dtype=torch.float64))

    y = torch.tensor([0., 0., 1.], dtype=torch.float64)

    def loss(model, indices):
        return torch.nn.functional.softplus(model.theta) - y[indices] * model.theta

    def target(model):
        return torch.sigmoid(model.theta)

    grid = np.linspace(-12, 12, 48001)
    logis = 1 / (1 + np.exp(-grid))
    ell = np.logaddexp(0, grid)[:, None] - grid[:, None] * y.numpy()
    output = []
    for beta, gamma, step in [(1., 2., .025), (1., 2., .0125), (.5, 2., .025), (1., 4., .025)]:
        def expectation(weights):
            log_q = -beta * (ell @ weights) - gamma / 2 * (grid - .4) ** 2
            q = np.exp(log_q - log_q.max())
            return float(q @ logis / q.sum())

        delta = 0.001
        weight = np.ones(3)
        bump = np.eye(3)[0] * delta
        finite = (expectation(weight + bump) - expectation(weight - bump)) / (2 * delta)
        q = np.exp(-beta * ell.sum(axis=1) - gamma / 2 * (grid - .4) ** 2)
        q /= q.sum()
        exact = float(-beta * (q @ (ell[:, 0] * logis) - (q @ ell[:, 0]) * (q @ logis)))
        s = Sampling(beta, gamma, step, 700, 1600, 6, 4, 3)
        losses, targets, _ = sample(Scalar(), loss, target, 3, s, 731)
        estimate, low, high, chains = influence(losses, targets, beta)
        diag = diagnostics(targets)
        covariance_product = ((losses[:, :, 0] - losses[:, :, 0].mean()) *
                              (targets - targets.mean()))
        covariance_diag = diagnostics(covariance_product)
        output.append({"settings": s.__dict__, "finite_difference": finite, "exact": exact,
                       "sgld": float(estimate[0]), "mc_interval": [float(low[0]), float(high[0])],
                       "chain_estimates": chains[:, 0].tolist(), "target_diagnostics": diag,
                       "covariance_diagnostics": covariance_diag,
                       "pass": bool(abs(finite - exact) < 1e-6 and
                                    abs(estimate[0] - exact) <= .25 * abs(exact) and
                                    high[0] < 0 and diag["ess"] >= 100 and diag["rhat"] < 1.05 and
                                    covariance_diag["ess"] >= 100 and covariance_diag["rhat"] < 1.05)})
    return output
