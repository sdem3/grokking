"""Resume the same AdamW state with different update rules."""
from copy import deepcopy
from math import ceil
from pathlib import Path

import torch

from .tasks import build
from .training import batches, evaluate


def norm(model):
    return torch.stack([p.square().sum() for p in model.parameters()]).sum().sqrt()


def paired_runs(task, size, seed, fork, end, variants, *, data, device, intervals=100,
                rescale_time=False, return_config=False):
    """Return branch metrics and, with return_config, the shared and per-branch settings."""
    if task not in ("addition", "mnist", "fashion"):
        raise ValueError(task)
    if not 0 <= fork < end or intervals < 1:
        raise ValueError("Expected 0 <= fork < end and positive intervals")
    ratios = {"baseline": 1., "wd0": 0., "wd03": .3, "wd3": 3.}
    allowed = set(ratios)
    if task == "addition":
        allowed.update(["head_only", "norm_fixed", "decay_only", "ce64"])
    if not variants or not set(variants) <= allowed:
        raise ValueError(f"Choose branches from {sorted(allowed)}")

    initial, train, test, loss, optimizer, cfg = build(task, size, seed, torch.device(device), Path(data))
    x, y = train
    order = batches(len(y), cfg, seed)
    for _ in range(fork):
        idx = next(order)
        optimizer.zero_grad(set_to_none=True)
        loss(initial(x[idx])[0], y[idx]).backward()
        optimizer.step()

    rows = []
    branches = {}
    for variant in variants:
        # Copy together: the optimizer must point to the copied parameters.
        model, opt = deepcopy((initial, optimizer))
        group = opt.param_groups[0]
        ratio = ratios.get(variant, 1.)
        group["weight_decay"] *= ratio
        target = norm(model).detach()
        if variant == "head_only":
            for name, p in model.named_parameters():
                p.requires_grad_(name == "readout.weight")

        order = batches(len(y), cfg, seed)
        for _ in range(fork):
            next(order)
        stop = end
        if rescale_time and ratio:
            stop = fork + ceil((end - fork) / ratio)
        branches[variant] = dict(weight_decay=group["weight_decay"], end=stop)
        schedule = {fork + round(i * (stop - fork) / intervals) for i in range(intervals + 1)}
        for step in range(fork, stop + 1):
            if step in schedule or step % 100 == 0:
                model.eval()
                acc, cost = evaluate(model, test, loss, 2048)
                train_acc, train_loss = evaluate(model, train, loss, 2048)
                rows.append(dict(variant=variant, step=step, weight_decay=group["weight_decay"],
                                 train_acc=train_acc, train_loss=train_loss, test_acc=acc, test_loss=cost,
                                 norm=norm(model).item(), clock_step=fork + ratio * (step - fork)))
                model.train()
            if step == stop:
                break
            if variant == "decay_only":
                with torch.no_grad():
                    for p in model.parameters():
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                continue

            idx = next(order)
            opt.zero_grad(set_to_none=True)
            z = model(x[idx])[0]
            cost = loss(z.double() if variant == "ce64" else z, y[idx])
            if not torch.isfinite(cost):
                raise FloatingPointError(f"{variant} at step {step}")
            cost.backward()
            opt.step()
            if variant == "norm_fixed":
                with torch.no_grad():
                    scale = target / norm(model)
                    for p in model.parameters():
                        p.mul_(scale)
    if return_config:
        cfg.pop("steps")
        cfg.update(device=str(x.device), fork=fork, end=end, intervals=intervals,
                   variants=list(variants), branches=branches, rescale_time=rescale_time)
        return rows, cfg
    return rows
