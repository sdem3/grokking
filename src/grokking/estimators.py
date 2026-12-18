"""Information about a discrete label in a continuous code."""
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from scipy.special import digamma

from .information import normalize


def mixed_ksg(z, y, k, seed, *, backend="scipy"):
    # All within-class distances are <= 2; different labels are >= 4 apart.
    # With >k points per class KSG then counts same-class neighbors (Ross).
    if k < 1 or np.unique(y, return_counts=True)[1].min() <= k:
        raise ValueError("Need more than k observations per class")
    z = np.asarray(z, dtype=float)
    z = z - z.mean(0)
    scale = np.abs(z).max()
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Invalid embedding")
    z = z / scale + np.random.default_rng(seed).normal(0, 1e-9, z.shape)
    if backend == "mutinfo":
        from mutinfo.estimators.knn import KSG
        return KSG(k_neighbors=k)(z, 4.0 * y[:, None])
    if backend != "scipy":
        raise ValueError(backend)

    # Count the point itself but exclude the kth neighbour on the boundary.
    radius = np.empty(len(z))
    counts = np.empty(len(z))
    for label in np.unique(y):
        mask = y == label
        group = z[mask]
        counts[mask] = len(group)
        radius[mask] = cKDTree(group).query(group, k=[k + 1], p=np.inf)[0][:, 0]
    m = cKDTree(z).query_ball_point(z, np.nextafter(radius, 0), p=np.inf, return_length=True)
    mi = digamma(len(z)) + digamma(k) - np.mean(digamma(counts) + digamma(m))
    return max(0., float(mi))


class Velocity(nn.Module):
    def __init__(self, d, classes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + classes + 1, 128), nn.SiLU(),
                                 nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, d))

    def forward(self, x, t, condition):
        return self.net(torch.cat([x, t[:, None], condition], 1))


def flow(h, y, seed, updates, sigma, device):
    from fmmi.estimator.mi import cFMMI
    torch.manual_seed(seed)
    labels = nn.functional.one_hot(torch.as_tensor(y).long()).float().to(device)
    h = normalize(h).to(device)
    model = cFMMI(Velocity(h.size(1), labels.size(1)), solver_factory=None).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    # Condition on discrete Y. Only continuous activations move along the path.
    cut = 3 * len(h) // 4
    for _ in range(updates):
        idx = torch.randint(cut, (256,), device=device)
        x = h[idx] + sigma * torch.randn_like(h[idx])
        loss = model.get_batch_loss(labels[idx], x, torch.rand(len(x), device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    batches = ((labels[cut:], h[cut:] + sigma * torch.randn_like(h[cut:])) for _ in range(32))
    return model.estimate(batches, device=device, exact_divergence=h.size(1) <= 8)
