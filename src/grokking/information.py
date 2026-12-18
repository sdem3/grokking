"""Gaussian channel on a finite sample. Information is measured in nats."""
import math

import torch


def normalize(h):
    h = h - h.mean(0)
    if not torch.isfinite(h).all() or h.std() == 0:
        raise ValueError("Constant or invalid representation")
    return h / h.square().mean().sqrt()


def entropy(p):
    return -torch.special.xlogy(p, p).sum(-1)


def plane(h, labels, sigma, repeats, seed):
    """I(X;Z), I(Y;Z), shuffled-label control and their Monte Carlo standard errors."""
    if sigma <= 0 or repeats < 2:
        raise ValueError("Use positive noise and at least two repeats")
    # Each input is equally likely. Normalize total signal power, not each axis.
    if (h == h[:1]).all():
        return [0.] * 6
    centers = normalize(h) / math.sqrt(h.size(1))
    gen = torch.Generator(device=h.device).manual_seed(seed)
    n = len(h)
    prior = entropy(labels.mean(0).view(2, -1))
    offset = centers.square().sum(1) / 2
    estimates = []
    for _ in range(repeats):
        z = centers + sigma * torch.randn(h.shape, generator=gen, device=h.device)
        # Posterior over all inputs; common -||z||² term cancels in softmax.
        px = ((z @ centers.T - offset) / sigma**2).softmax(1)
        py = (px @ labels).view(n, 2, -1)
        ix = math.log(n) - entropy(px).mean()
        iy = prior - entropy(py).mean(0)
        estimates.append(torch.cat([ix[None], iy]))
    values = torch.stack(estimates)
    return torch.cat([values.mean(0), values.std(0) / math.sqrt(repeats)]).tolist()
