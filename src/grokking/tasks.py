"""Six grokking tasks. Run this file once to download and verify the data."""

import argparse
import gzip
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


FILES = {
    "mnist.npz": "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1",
    "imdb.npz": "69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f",
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def checked(data, name):
    path = data / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def images(data, task, size, seed):
    if task == "mnist":
        with np.load(checked(data, "mnist.npz")) as d:
            x, y = d["x_train"], d["y_train"]
            xt, yt = d["x_test"], d["y_test"]
        mean, std = 0.1307, 0.3081
    else:
        def read(prefix):
            raw = gzip.decompress(checked(data, prefix + "-images-idx3-ubyte.gz").read_bytes())
            labels = gzip.decompress(checked(data, prefix + "-labels-idx1-ubyte.gz").read_bytes())
            return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784), np.frombuffer(labels, np.uint8, offset=8)

        x, y = read("train")
        xt, yt = read("t10k")
        mean, std = 0.2860, 0.3530

    def tensors(a, b):
        return (torch.tensor(a).float().reshape(-1, 784) / 255 - mean) / std, torch.tensor(b).long()

    idx = np.random.RandomState(seed).choice(len(x), size, replace=False)
    return tensors(x[idx], y[idx]), tensors(xt, yt)


def reviews(data, size, seed):
    if size < 1:
        raise ValueError("Expected a positive number of reviews")
    # The published Keras file stores variable-length sequences as object arrays.
    # Check its exact bytes before allowing NumPy to deserialize these arrays.
    with np.load(checked(data, "imdb.npz"), allow_pickle=True) as d:
        rng = np.random.RandomState(seed)
        splits = []
        for split, count in (("train", size), ("test", 1000)):
            seq, y = d["x_" + split], d["y_" + split]
            # Alternate the extra review between classes for odd sample sizes.
            counts = [count // 2, count // 2]
            counts[seed % 2] += count % 2
            idx = np.concatenate([rng.choice(np.flatnonzero(y == c), n, replace=False)
                                  for c, n in enumerate(counts)])
            rng.shuffle(idx)
            def encode(words):
                row = np.zeros(500, dtype=np.int64)
                tokens = [w for w in words if 0 < w <= 1000][-500:]
                if tokens:
                    row[-len(tokens):] = tokens
                return row

            x = np.stack([encode(seq[i]) for i in idx])
            if split == "test":
                # Distinct review IDs can coincide after restricting the vocabulary.
                train_rows = {row.tobytes() for row in splits[0][0].numpy()}
                used = train_rows | {row.tobytes() for row in x}
                candidates = iter(rng.permutation(len(seq)))
                for i, row in enumerate(x):
                    if row.tobytes() not in train_rows:
                        continue
                    for j in candidates:
                        if y[j] != y[idx[i]]:
                            continue
                        replacement = encode(seq[j])
                        if replacement.tobytes() not in used:
                            x[i], idx[i] = replacement, j
                            used.add(replacement.tobytes())
                            break
                    else:
                        raise ValueError("No disjoint IMDb replacement")
            splits.append((torch.from_numpy(x), torch.tensor(y[idx]).long()))
    return splits


class MLP(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))

    def forward(self, x):
        acts = {}
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                acts[f"hidden{i + 1}"] = x
        return x, acts


class Reviews(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(1001, 64)
        self.lstm1 = nn.LSTM(64, 128, batch_first=True)
        self.lstm2 = nn.LSTM(128, 128, batch_first=True)
        self.readout = nn.Linear(128, 1)

    def forward(self, tokens):
        emb = self.embedding(tokens)
        first, _ = self.lstm1(emb)
        second, _ = self.lstm2(first)
        return self.readout(second[:, -1]), {"embedding": emb, "lstm1": first, "lstm2": second}


class Arithmetic(nn.Module):
    def __init__(self, p):
        super().__init__()
        division = p == 97
        length = 4 if division else 3
        self.embedding = nn.Embedding(p + length - 2, 128)
        if division:
            phase = torch.arange(length)[:, None] / (10000 ** (torch.arange(0, 128, 2) / 128))
            self.register_buffer("position", torch.stack([phase.sin(), phase.cos()], -1).flatten(1))
        else:
            nn.init.normal_(self.embedding.weight, std=128 ** -0.5)
            self.position = nn.Parameter(torch.randn(length, 128) / 128 ** 0.5)
        self.register_buffer("mask", torch.ones(length, length, dtype=torch.bool).triu(1))
        self.blocks = nn.ModuleList()
        for _ in range(2 if division else 1):
            block = nn.ModuleDict({
                "attn": nn.MultiheadAttention(128, 4, bias=False, batch_first=True),
                "up": nn.Linear(128, 512, bias=not division),
                "down": nn.Linear(512, 128, bias=not division),
                "norm1": nn.LayerNorm(128) if division else nn.Identity(),
                "norm2": nn.LayerNorm(128) if division else nn.Identity(),
            })
            self.blocks.append(block)
        self.readout = nn.Linear(128, p, bias=False)
        if not division:
            for name, parameter in self.named_parameters():
                if parameter.ndim == 1:
                    nn.init.zeros_(parameter)
                elif name not in ("position", "embedding.weight"):
                    nn.init.normal_(parameter, std=parameter.size(1) ** -0.5)

    def forward(self, tokens):
        x = self.embedding(tokens) + self.position
        acts = {"input": x}
        for i, block in enumerate(self.blocks):
            a = block.attn(x, x, x, attn_mask=self.mask, need_weights=False)[0]
            x = block.norm1(x + a)
            acts[f"attention{i}"] = x
            h = F.relu(block.up(x))
            acts[f"mlp{i}"] = h
            x = block.norm2(x + block.down(h))
            acts[f"residual{i}"] = x
        return self.readout(x[:, -1]), acts


def arithmetic(p, size, rng):
    a, b = torch.cartesian_prod(torch.arange(p), torch.arange(int(p == 97), p)).T
    eq = torch.full_like(a, p)
    if p == 113:
        x = torch.stack((a, b, eq), dim=1)
        y = (a + b) % p
    else:
        x = torch.stack((a, eq + 1, b, eq), dim=1)
        inverse = torch.tensor([pow(i, -1, p) for i in range(1, p)])
        y = (a * inverse[b - 1]) % p
    indices = torch.randperm(len(a), generator=rng)
    cut = len(a) * size // 100
    # Fixed tail first: same held-out probe across the three training fractions.
    return [(x[idx], y[idx]) for idx in (indices[:cut], indices[cut:].flip(0))]


def hinge(z, y):
    return F.relu(1 - z[:, 0] * (2 * y - 1)).mean()


def mse(z, y):
    return F.mse_loss(z, F.one_hot(y, 10).to(z.dtype))


def binary(z, y):
    return F.binary_cross_entropy_with_logits(z[:, 0], y.float())


class Factorized(nn.Sequential):
    def forward(self, x):
        h = self[2](self[1](self[0](x)))
        return self[3](h), {"hidden1": h}


def parity(size, rng, test_seed):
    if size < 1:
        raise ValueError("Expected a positive number of parity examples")

    def sample(n, generator):
        return 2 * torch.randint(0, 2, (n, 40), generator=generator) - 1

    # Each 40-bit input has a unique integer key. Keep the test set fixed
    # and redraw only training rows that also occur in the test set.
    bits = 1 << torch.arange(40)
    test_rng = torch.Generator().manual_seed(test_seed)
    test = sample(10000, test_rng)
    if rng.initial_seed() == test_seed:
        rng.set_state(test_rng.get_state())
    test_keys = test @ bits
    train = sample(size, rng)
    overlap = torch.isin(train @ bits, test_keys)
    while overlap.any():
        train[overlap] = sample(int(overlap.sum()), rng)
        overlap = torch.isin(train @ bits, test_keys)

    def labeled(x):
        return x.float(), (1 + x[:, :3].prod(1)) // 2

    return labeled(train), labeled(test)


def build(task, size, seed, device, data, architecture=None):
    if architecture is not None and task != "addition":
        raise ValueError("Alternative architectures are defined only for addition")
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    cfg = dict(sampling="epoch", warmup=0, size=size, seed=seed, task=task)
    if task in ("addition", "division"):
        add = task == "addition"
        p = 113 if add else 97
        train, test = arithmetic(p, size, rng)
        if architecture is None:
            model = Arithmetic(p)
        else:
            if architecture not in ("hot1", "hot2", "scalar1", "scalar2", "factor"):
                raise ValueError(architecture)

            def encode(split):
                pairs = split[0][:, :2]
                if architecture.startswith("scalar"):
                    return pairs.float() / 56 - 1, split[1]
                return F.one_hot(pairs, p).flatten(1).float(), split[1]

            train, test = encode(train), encode(test)
            if architecture == "factor":
                model = Factorized(nn.Linear(2*p, 128, bias=False), nn.Linear(128, 512),
                                   nn.ReLU(), nn.Linear(512, p))
            else:
                model = MLP([train[0].size(1)] + [512] * int(architecture[-1]) + [p])
        loss = F.cross_entropy
        if architecture is None:
            cfg.update(source="2301.05217" if add else "2201.02177", width=128, heads=4,
                       blocks=len(model.blocks), mlp_width=512, layer_norm=not add)
        else:
            cfg.update(architecture=architecture)
        cfg.update(modulus=p, steps=40000 if add else 100000, warmup=0 if add else 10,
                   sampling="full" if add else "epoch", batch_size=len(train[0]) if add else 512)
    elif task == "parity":
        test_seed = 424242
        train, test = parity(size, rng, test_seed)
        dims = [40, 1000, 1]
        model = MLP(dims)
        loss = hinge
        cfg.update(source="2303.11873", dims=dims, useful=[0, 1, 2], test_seed=test_seed,
                   batch_size=32, steps=3000 * ((size + 31) // 32))
    elif task in ("mnist", "fashion"):
        mnist = task == "mnist"
        train, test = images(data, task, size, seed)
        dims = [784] + [200] * (2 if mnist else 3) + [10]
        model = MLP(dims)
        loss = mse
        cfg.update(source="Pqlet@6307a54819d1a1e900778c0cb901b552a54a0676" if mnist else "2509.20829",
                   dims=dims, scale=8, batch_size=200 if mnist else 100, steps=100000 if mnist else 300000)
    elif task == "imdb":
        train, test = reviews(data, size, seed)
        model = Reviews()
        loss = binary
        cfg.update(source="2210.01117", scale=6, vocab=1000, length=500, hidden=128, embedding=64,
                   layers=2, batch_size=50, steps=10000)
    else:
        raise ValueError(task)

    with torch.no_grad():
        for param in model.parameters():
            param.mul_(cfg.get("scale", 1))
    model.to(device)
    if task == "parity":
        opt = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.01)
    elif task in ("addition", "division"):
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1, betas=(0.9, 0.98))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1 if task == "imdb" else 0.01)
    cfg.setdefault("architecture", type(model).__name__)
    cfg.update(optimizer=type(opt).__name__, lr=opt.defaults["lr"], weight_decay=opt.defaults["weight_decay"],
               betas=opt.defaults.get("betas"), loss=loss.__name__, n_train=len(train[1]), n_test=len(test[1]))
    return model, tuple(t.to(device) for t in train), tuple(t.to(device) for t in test), loss, opt, cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    data = parser.parse_args().data
    data.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not (data / name).exists():
            urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/" + name, data / name)
        print("SHA256 OK", checked(data, name))
