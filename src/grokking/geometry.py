"""Loss decomposition and within-class variation on a fixed sample."""
import torch
import torch.nn.functional as F


def rank(s):
    p = s / s.sum().clamp_min(1e-30)
    return torch.where(s.sum() > 0, torch.exp(-torch.special.xlogy(p, p).sum()), 0.)


def effective_rank(h):
    x = h - h.mean(0)
    x[:, (h == h[:1]).all(0)] = 0
    return rank(torch.linalg.eigvalsh(x.T @ x / (len(h) - 1)).clamp_min(0)).item()


def centers(h, y, classes):
    count = torch.bincount(y, minlength=classes)
    if not (count > 0).all():
        raise ValueError("The sample must contain all classes")
    mu = h.new_zeros((classes, h.shape[1])).index_add_(0, y, h) / count[:, None]
    return mu, h - mu[y]


def decompose(z, y, mse):
    z = z.double()
    mu, e = centers(z, y, z.shape[1])
    mean = mu[y]
    if mse:
        loss = F.mse_loss(z, F.one_hot(y, z.shape[1]).double())
        center = F.mse_loss(mean, F.one_hot(y, z.shape[1]).double())
        gap = e.square().mean()
        quadratic = gap
    else:
        loss = F.cross_entropy(z, y)
        center = F.cross_entropy(mean, y)
        logp = z.log_softmax(1)
        logq = mean.log_softmax(1)
        # Bregman identity: KL(center prediction || individual prediction).
        q = logq.exp()
        gap = (q * (logq - logp)).sum(1).mean()
        quadratic = .5 * ((q * e.square()).sum(1) - (q * e).sum(1).square()).mean()
    assert abs(float(loss-center-gap)) < 1e-9 * (1 + float(loss))
    return dict(loss=float(loss), center_loss=float(center), gap=float(gap),
                quadratic=float(quadratic), accuracy=float((z.argmax(1) == y).double().mean()),
                output_within=float(e.square().sum(1).mean()), identity_error=float(loss-center-gap))


def geometry(h, y, sigma=.4):
    if sigma <= 0 or (h == h[:1]).all():
        raise ValueError("Expected positive noise and a nonconstant layer")
    h = h.double()
    mu, e = centers(h, y, int(y.max())+1)
    c = h-h.mean(0)
    power = c.square().sum(1).mean()
    within = e.square().sum(1).mean()
    cov = c.T @ c / len(h) / power
    upper_x = .5 * torch.log1p(torch.linalg.eigvalsh(cov).clamp_min(0)/sigma**2).sum()
    upper_c = 0.
    for cls in range(len(mu)):
        v = e[y == cls] / power.sqrt()
        # Sylvester identity reduces log det to the smaller of sample and feature dimensions.
        gram = (v @ v.T if len(v) < v.shape[1] else v.T @ v) / len(v)
        upper_c += len(v)/len(h) * .5 * torch.log1p(torch.linalg.eigvalsh(gram).clamp_min(0)/sigma**2).sum()
    return dict(power=float(power), within=float(within), within_fraction=float(within/power),
                upper_x=float(upper_x), upper_c=float(upper_c), trace_bound=float(within/power/(2*sigma**2)))
