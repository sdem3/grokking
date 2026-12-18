"""Fit each encoder on the selected layer at a single training step."""
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def compress(h, method, d, seed):
    if method == "pca":
        return PCA(d, svd_solver="full").fit_transform(h.numpy())
    if method == "tsne":
        return TSNE(d, perplexity=30, random_state=seed, max_iter=750,
                    method="barnes_hut" if d <= 3 else "exact").fit_transform(h.numpy())
    if method == "umap":
        from umap import UMAP
        return UMAP(n_components=d, random_state=seed, n_neighbors=15, min_dist=0.1,
                    compatibility_layout=True, n_jobs=1).fit_transform(h.numpy())
    if method != "ae":
        raise ValueError(method)
    torch.manual_seed(seed)
    width = h.size(1)
    encoder = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, d))
    ae = nn.Sequential(encoder, nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, width))
    opt = torch.optim.Adam(ae.parameters(), lr=0.003)
    for _ in range(50):
        for batch in torch.randperm(len(h)).split(256):
            loss = (ae(h[batch]) - h[batch]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return encoder(h).detach().numpy()


def vae(h, d, seed):
    torch.manual_seed(seed)
    width = h.size(1)
    encoder = nn.Sequential(nn.Linear(width, 96), nn.ReLU(), nn.Linear(96, 2 * d))
    decoder = nn.Sequential(nn.Linear(d, 96), nn.ReLU(), nn.Linear(96, width))
    opt = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=.003)
    for _ in range(35):
        for idx in torch.randperm(len(h)).split(512):
            mu, logvar = encoder(h[idx]).chunk(2, 1)
            z = mu + (.5 * logvar).exp() * torch.randn_like(mu)
            # Negative ELBO for unit Gaussian observation noise, summed over coordinates.
            recon = (decoder(z) - h[idx]).square().sum(1)
            kl = (mu.square() + logvar.exp() - 1 - logvar).sum(1)
            loss = .5 * (recon + kl).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        mu, logvar = encoder(h).chunk(2, 1)
        gen = torch.Generator().manual_seed(seed + 1)
        draw = mu + (.5 * logvar).exp() * torch.randn(mu.shape, generator=gen)
        kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1).mean()
        return mu.numpy(), draw.numpy(), kl.item(), (decoder(mu) - h).square().mean().item()
