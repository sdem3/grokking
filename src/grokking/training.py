"""Train a classifier and retain one representation on a fixed test probe."""
import math
from pathlib import Path

import numpy as np
import torch

from .tasks import build


def batches(n, config, seed):
    rng = torch.Generator().manual_seed(seed)
    b = config["batch_size"]
    while True:
        if config["sampling"] == "full":
            yield slice(None)
        elif config["sampling"] == "random":
            yield torch.randint(n, (b,), generator=rng)
        else:
            yield from torch.randperm(n, generator=rng).split(b)


@torch.no_grad()
def evaluate(model, split, loss, batch):
    x, y = split
    z = torch.cat([model(xb)[0] for xb in x.split(batch)])
    pred = (z[:, 0] > 0).long() if z.size(1) == 1 else z.argmax(1)
    return (pred == y).float().mean().item(), loss(z, y).item()


def transition(history):
    """Trigger an extra snapshot, not a decision about grokking."""
    recent = history[-10:]
    if len(recent) < 10 or min(r["train_acc"] for r in recent) < 0.98:
        return False
    test = np.array([r["test_acc"] for r in recent])
    return test[-3:].min() > test[:7].mean() + max(0.02, 3 * test[:7].std())


def train(task, size, *, layer=None, probe=None, seed=0, device="cpu", steps=None, lr=None,
          weight_decay=None, intervals=100, data="data", architecture=None, split="test",
          return_config=False):
    """Return metrics, (layer output, logits) by step, and labels on a fixed probe.

    For arithmetic tasks size is a percentage of pairs. For other tasks it
    is the number of examples. Without a layer, no representations are stored.
    Set return_config to include the resolved training settings as a fourth value.
    """
    if task in ("addition", "division") and not 0 < size < 100:
        raise ValueError("Expected a training percentage between 0 and 100")
    model, train_set, test_set, loss, opt, cfg = build(
        task, size, seed, torch.device(device), Path(data), architecture
    )
    steps = cfg["steps"] if steps is None else steps
    if steps < 1 or intervals < 1:
        raise ValueError("Both steps and intervals must be positive")
    x, y = {"train": train_set, "test": test_set}[split]
    if probe is not None:
        probe = np.asarray(probe)
        if (probe.ndim != 1 or len(probe) < 2 or not np.issubdtype(probe.dtype, np.integer)
                or probe.min() < 0 or probe.max() >= len(y) or len(np.unique(probe)) != len(probe)):
            raise ValueError("Expected distinct indices within the selected split")
        x, y = x[probe], y[probe]
    group = opt.param_groups[0]
    lr = group["lr"] if lr is None else lr
    if weight_decay is not None:
        group["weight_decay"] = weight_decay
    if lr <= 0 or group["weight_decay"] < 0:
        raise ValueError("Expected a positive learning rate and nonnegative weight decay")

    intervals = min(steps, intervals)
    schedule = {round(i * steps / intervals) for i in range(intervals + 1)}
    last_extra = -steps
    order = batches(len(train_set[1]), cfg, seed)
    epoch = math.ceil(len(train_set[1]) / cfg["batch_size"])
    batch = 128 if task == "imdb" else 2048
    history, features = [], {}

    for step in range(steps + 1):
        period = epoch if task == "parity" else (10 if step <= 1000 else 100)
        if step in schedule or step % period == 0:
            model.eval()
            train_acc, train_loss = evaluate(model, train_set, loss, batch)
            test_acc, test_loss = evaluate(model, test_set, loss, batch)
            history.append(dict(step=step, train_acc=train_acc, test_acc=test_acc,
                                train_loss=train_loss, test_loss=test_loss))
            if step not in schedule and step - last_extra >= max(1, steps // 20) and transition(history):
                last_extra = step + 1
                schedule.add(last_extra)
            if layer is not None and step in schedule:
                with torch.no_grad():
                    hidden, scores = [], []
                    for xb in x.split(batch):
                        z, layers = model(xb)
                        h = z if layer == "logits" else layers[layer]
                        # Measure the position used by the sequence classifier.
                        hidden.append((h[:, -1] if h.ndim == 3 else h).cpu())
                        scores.append(z.cpu())
                    features[step] = torch.cat(hidden), torch.cat(scores)
            model.train()
        if step == steps:
            break

        idx = next(order)
        opt.zero_grad(set_to_none=True)
        if cfg["warmup"]:
            group["lr"] = lr * min(1., (step + 1) / cfg["warmup"])
        else:
            group["lr"] = lr
        logits, _ = model(train_set[0][idx])
        cost = loss(logits, train_set[1][idx])
        if not torch.isfinite(cost):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        cost.backward()
        opt.step()

    if return_config:
        cfg.update(steps=steps, intervals=intervals, lr=lr, weight_decay=group["weight_decay"],
                   device=str(train_set[0].device), layer=layer, split=split)
        return history, features, y.cpu(), cfg
    return history, features, y.cpu()
