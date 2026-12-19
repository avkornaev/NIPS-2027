"""Train matched quadrant observers on frozen binary CIFAR preview features."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from minimal_doubt_observer import (
    MASKS, batches, fit_observer, fit_student, hash_indices, load_batch,
    load_training, optimizer, predict_observer, view,
)
from resolvable_observer import PAIRS, binary_labels, fit_new_observers, split


WIDTH = 64
GLOBAL_DIM = 130 + 4
GLOBAL_WIDTH = round((GLOBAL_DIM + 64 + 3) * WIDTH / (GLOBAL_DIM + 3))
VARIANTS = {"global_control": None, "spatial4": 4, "spatial8": 8, "shuffle8": 8}
MODELS = ("baseline", *VARIANTS)


def quadrant_pool(maps):
    n, channels, height, width = maps.shape
    quadrants = maps.reshape(n, channels, 2, height // 2, 2, width // 2)
    return quadrants.mean((3, 5)).flatten(2).transpose(1, 2)


@torch.no_grad()
def extract(model, x, device):
    features = np.empty((len(x), 130), dtype=np.float32)
    logits = np.empty((len(x), 5, 2), dtype=np.float32)
    local = {8: np.empty((len(x), 4, 64), dtype=np.float32),
             4: np.empty((len(x), 4, 96), dtype=np.float32)}
    masks = MASKS.to(device)
    pools = [layer for layer in model.conv if isinstance(layer, nn.MaxPool2d)]
    maps = {}

    def capture(size):
        def hook(_layer, _inputs, output):
            maps[size] = quadrant_pool(output)
        return hook

    for idx in batches(np.arange(len(x)), 256):
        images = x[idx].to(device)
        hooks = [layer.register_forward_hook(capture(size)) for layer, size in zip(pools[1:], (8, 4))]
        try:
            f, z = model(view(images, masks[0].expand(len(idx), -1, -1, -1)))
        finally:
            for hook in hooks:
                hook.remove()
        logits[idx, 0] = z.cpu().numpy()
        features[idx] = torch.cat([f, z], dim=1).cpu().numpy()
        for size, descriptors in maps.items():
            local[size][idx] = descriptors.cpu().numpy()
        for j, mask in enumerate(masks[1:], 1):
            _, z = model(view(images, mask.expand(len(idx), -1, -1, -1)))
            logits[idx, j] = z.cpu().numpy()
    return features, local, logits


def fit_standardizer(x, axes):
    mean = x.mean(axis=axes)
    std = x.std(axis=axes)
    return mean, np.where(std < 1e-3, 1, std)


def shuffle_descriptors(local, seed):
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(4) for _ in local])
    return local[np.arange(len(local))[:, None], order]


def action_inputs(global_features, local=None):
    n = len(global_features)
    features = np.broadcast_to(global_features[:, None, :], (n, 4, global_features.shape[1]))
    position = np.broadcast_to(np.eye(4, dtype=np.float32), (n, 4, 4))
    parts = (features, position) if local is None else (features, position, local)
    return np.concatenate(parts, axis=2)


def action_loss(output, correct):
    current, future = correct[:, :1], correct[:, 1:]
    opportunity = (1 - current) * future.amax(dim=1, keepdim=True)
    repair = F.binary_cross_entropy_with_logits(output[..., 0], future, reduction="none")
    damage = F.binary_cross_entropy_with_logits(output[..., 1], 1 - future, reduction="none")
    return (opportunity * repair + current * damage).mean()


def fit_action(features, correct, name, seed, device, smoke):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    width = GLOBAL_WIDTH if name == "global_control" else WIDTH
    model = nn.Sequential(nn.Linear(features.shape[2], width), nn.ReLU(), nn.Linear(width, 2)).to(device)
    opt = optimizer(model)
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    y = torch.as_tensor(correct, dtype=torch.float32, device=device)
    for epoch in range(1, (1 if smoke else 25) + 1):
        total = 0.
        for idx in batches(rng.permutation(len(x))):
            idx = torch.from_numpy(idx).to(device)
            loss = action_loss(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        print(f"{name} observer epoch {epoch}: {total / len(x):.4f}", flush=True)
    return model.eval().requires_grad_(False)


def gains(c, r, u, damage):
    return (1 - c[:, None]) * r[:, None] * u - c[:, None] * damage


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def train(data: Path, seed: int, device: str, smoke: bool, pair: str):
    classes = PAIRS[pair]
    device = torch.device(device)
    images, labels = load_training(data)
    student_ids, observer_ids, validation_ids, *smoke_ids = split(labels, smoke, classes)

    x = torch.from_numpy(images[student_ids]).float() / 255
    mean = x.mean((0, 2, 3), keepdim=True)
    std = x.std((0, 2, 3), keepdim=True)

    def normalize(raw):
        return (torch.from_numpy(raw).float() / 255 - mean) / std

    student = fit_student((x - mean) / std, torch.from_numpy(binary_labels(labels[student_ids], classes)),
                          device, seed, smoke)
    features, local, logits = extract(student, normalize(images[observer_ids]), device)
    correct = logits.argmax(axis=2) == binary_labels(labels[observer_ids], classes)[:, None]
    global_mean, global_std = fit_standardizer(features, 0)
    local_stats = {size: fit_standardizer(a, (0, 1)) for size, a in local.items()}

    def standardize(features, local):
        return ((features - global_mean) / global_std,
                {size: (a - local_stats[size][0]) / local_stats[size][1] for size, a in local.items()})

    def inputs(features, local, name, shuffle_seed):
        descriptors = local.get(VARIANTS[name])
        if name == "shuffle8":
            descriptors = shuffle_descriptors(descriptors, shuffle_seed)
        return action_inputs(features, descriptors)

    features, local = standardize(features, local)
    recovery = fit_observer(features, correct, "recovery", seed, device, smoke)
    baseline = fit_new_observers(features, correct, seed, device, smoke)["factored"]
    models = {name: fit_action(inputs(features, local, name, seed * 10 + 7),
                               correct, name, seed * 10 + 6, device, smoke)
              for name in VARIANTS}

    if smoke:
        test_ids = smoke_ids[0]
        test_images, test_labels = images[test_ids], labels[test_ids]
    else:
        official_images, official_labels = load_batch(data / "test_batch")
        test_ids = np.flatnonzero(np.isin(official_labels, classes))
        test_images, test_labels = official_images[test_ids], official_labels[test_ids]
    ids = np.concatenate([validation_ids, test_ids])
    test = np.arange(len(ids)) >= len(validation_ids)
    y = binary_labels(np.concatenate([labels[validation_ids], test_labels]), classes)

    features, local, logits = extract(student, normalize(np.concatenate([images[validation_ids], test_images])), device)
    features, local = standardize(features, local)
    original = predict_observer(recovery, features, device)
    factored = predict_observer(baseline, features, device)
    c, r = original[:, 0], factored[:, 0]
    estimates = {"baseline": gains(c, r, factored[:, 1:], original[:, 5:])}
    for name, model in models.items():
        if name == "shuffle8":
            # Draw independent per-image permutations for each held-out partition.
            x = np.concatenate([
                inputs(features[mask], {size: a[mask] for size, a in local.items()}, name, seed * 10 + offset)
                for mask, offset in ((~test, 8), (test, 9))
            ])
        else:
            x = inputs(features, local, name, None)
        outputs = predict_observer(model, x, device)
        estimates[name] = gains(c, r, outputs[..., 0], outputs[..., 1])
    counts = dict(baseline=count_parameters(baseline) + count_parameters(recovery),
                  recovery=count_parameters(recovery), factored=count_parameters(baseline),
                  **{name: count_parameters(model) for name, model in models.items()})
    hashes = {name: hash_indices(indices) for name, indices in
              zip(("student", "observer", "validation", "test"),
                  (student_ids, observer_ids, validation_ids, test_ids))}
    return dict(ids=ids, test=test, y=y, pred=logits.argmax(axis=2), c=c, r=r,
                split_hashes=np.asarray(json.dumps(hashes, sort_keys=True)),
                param_counts=np.asarray(json.dumps(counts, sort_keys=True)), **estimates)
