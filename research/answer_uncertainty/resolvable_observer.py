"""Fit resolvability observers alongside the original binary CIFAR controls."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from minimal_doubt_observer import (
    batches, evaluate_student, fit_observer, fit_student, hash_indices, load_batch,
    load_training, optimizer, predict_observer,
)


PAIRS = {"cat_dog": (3, 5), "auto_truck": (1, 9)}


def split(labels, smoke, classes):
    sizes = (100, 50, 20, 20) if smoke else (3000, 1500, 500)
    boundaries = np.cumsum([0, *sizes])
    rng = np.random.default_rng(2027)
    groups = [[] for _ in sizes]
    for label in classes:
        ids = rng.permutation(np.flatnonzero(labels == label))
        if len(ids) < boundaries[-1]:
            raise ValueError(f"Insufficient images for class {label}")
        for group, start, end in zip(groups, boundaries[:-1], boundaries[1:]):
            group.extend(ids[start:end])
    return [np.asarray(group, dtype=np.int64) for group in groups]


def binary_labels(labels, classes):
    return (labels == classes[1]).astype(np.int64)


def resolvability_loss(output, revealed):
    any_repair = revealed.amax(dim=1)
    event_loss = F.binary_cross_entropy_with_logits(output[:, 0], any_repair, reduction="none")
    action_loss = F.binary_cross_entropy_with_logits(output[:, 1:], revealed, reduction="none")
    return (event_loss + any_repair * action_loss.mean(dim=1)).mean()


def fit_new_observers(features, correct, seed, device, smoke):
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    d = torch.as_tensor(correct, dtype=torch.float32, device=device)
    wrong = np.flatnonzero(~correct[:, 0])
    gain_targets = (d[:, 1:] - d[:, :1] + 1).long()
    models = {}
    for kind, width in (("direct", 4), ("factored", 5), ("gain", 12)):
        # Reset to the same seed for both repair models so their hidden weights
        # and the order of the wrong-preview batches are identical.
        training_seed = seed * 10 + (5 if kind == "gain" else 4)
        torch.manual_seed(training_seed)
        rng = np.random.default_rng(training_seed)
        model = nn.Sequential(nn.Linear(130, 64), nn.ReLU(), nn.Linear(64, width)).to(device)
        opt = optimizer(model)
        eligible = np.arange(len(correct)) if kind == "gain" else wrong
        if not len(eligible):
            print(f"{kind} observer {seed}: no wrong previews, using initialized model", flush=True)
        for epoch in range(1, (1 if smoke else 25) + 1):
            total = 0.
            for idx in batches(rng.permutation(eligible)):
                idx = torch.from_numpy(idx).to(device)
                output = model(x[idx])
                if kind == "gain":
                    loss = F.cross_entropy(output.reshape(-1, 3), gain_targets[idx].reshape(-1))
                elif kind == "direct":
                    loss = F.binary_cross_entropy_with_logits(output, d[idx, 1:])
                else:
                    loss = resolvability_loss(output, d[idx, 1:])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            if len(eligible):
                print(f"{kind} observer {seed} epoch {epoch}: {total / len(eligible):.4f}", flush=True)
        models[kind] = model.eval()
    return models


@torch.no_grad()
def predict_gain(model, features, device):
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    parts = [model(x[idx]).reshape(-1, 4, 3).softmax(dim=-1).cpu()
             for idx in batches(np.arange(len(x)), 256)]
    return torch.cat(parts).numpy()


def train(data: Path, seed: int, device: str, smoke: bool, pair: str):
    """Train fresh models for a seed and return validation and test predictions."""
    classes = PAIRS[pair]
    device = torch.device(device)
    data = Path(data)
    images, labels = load_training(data)
    student_ids, observer_ids, validation_ids, *smoke_ids = split(labels, smoke, classes)

    x = torch.from_numpy(images[student_ids]).float() / 255
    mean = x.mean((0, 2, 3), keepdim=True)
    std = x.std((0, 2, 3), keepdim=True)

    def normalize(raw):
        return (torch.from_numpy(raw).float() / 255 - mean) / std

    model = fit_student((x - mean) / std, torch.from_numpy(binary_labels(labels[student_ids], classes)),
                        device, seed, smoke)
    features, logits, _ = evaluate_student(model, normalize(images[observer_ids]), device)
    correct = logits.argmax(axis=2) == binary_labels(labels[observer_ids], classes)[:, None]
    feature_mean = features.mean(axis=0)
    feature_std = features.std(axis=0)
    feature_std[feature_std < 1e-3] = 1
    features = (features - feature_mean) / feature_std
    observers = {kind: fit_observer(features, correct, kind, seed, device, smoke)
                 for kind in ("certainty", "minimal", "recovery")}

    extra = fit_new_observers(features, correct, seed, device, smoke)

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
    features, logits, p = evaluate_student(
        model, normalize(np.concatenate([images[validation_ids], test_images])), device
    )
    features = (features - feature_mean) / feature_std
    certainty = predict_observer(observers["certainty"], features, device)[:, 0]
    minimal = predict_observer(observers["minimal"], features, device)
    conditional = predict_observer(observers["recovery"], features, device)
    c = conditional[:, :1]
    repair, damage = conditional[:, 1:5], conditional[:, 5:9]
    recovery = np.concatenate([c, (1 - c) * repair + c * (1 - damage)], axis=1)
    direct = predict_observer(extra["direct"], features, device)
    factored = predict_observer(extra["factored"], features, device)
    gain = predict_gain(extra["gain"], features, device)
    hashes = {name: hash_indices(indices) for name, indices in
              zip(("student", "observer", "validation", "test"),
                  (student_ids, observer_ids, validation_ids, test_ids))}
    return dict(ids=ids, test=test, y=y, pred=logits.argmax(axis=2), p=p, logits=logits[:, 0],
                certainty=certainty, minimal=minimal, recovery=recovery, repair=repair,
                damage=damage, direct=direct, r=factored[:, 0], u=factored[:, 1:],
                gain=gain, split_hashes=np.asarray(json.dumps(hashes, sort_keys=True)))
