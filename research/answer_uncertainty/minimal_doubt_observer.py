"""Fit a binary CIFAR-10 student and preview-only correctness observers."""

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CLASSES = (3, 5)  # cat, dog
VIEWS = (0, 1, 2, 4, 8)  # preview, TL, TR, BL, BR
MASKS = torch.tensor(
    [[(state >> quadrant) & 1 for quadrant in range(4)] for state in VIEWS],
    dtype=torch.float32,
).reshape(5, 1, 2, 2).repeat_interleave(16, 2).repeat_interleave(16, 3)
BATCH_SIZE = 128


def load_batch(path: Path):
    with path.open("rb") as handle:
        batch = pickle.load(handle, encoding="bytes")
    return batch[b"data"].reshape(-1, 3, 32, 32), np.asarray(batch[b"labels"])


def load_training(data: Path):
    batches = [load_batch(data / f"data_batch_{i}") for i in range(1, 6)]
    return np.concatenate([x for x, _ in batches]), np.concatenate([y for _, y in batches])


def split(labels, smoke):
    sizes = (100, 50, 20, 20) if smoke else (3000, 1500, 500)
    boundaries = np.cumsum([0, *sizes])
    rng = np.random.default_rng(2027)
    groups = [[] for _ in sizes]
    for label in CLASSES:
        ids = rng.permutation(np.flatnonzero(labels == label))
        if len(ids) < boundaries[-1]:
            raise ValueError(f"Insufficient images for class {label}")
        for group, start, end in zip(groups, boundaries[:-1], boundaries[1:]):
            group.extend(ids[start:end])
    return [np.asarray(group, dtype=np.int64) for group in groups]


def binary_labels(labels):
    return (labels == CLASSES[1]).astype(np.int64)


def view(x, mask):
    preview = F.avg_pool2d(x, 4).repeat_interleave(4, 2).repeat_interleave(4, 3)
    return torch.cat([torch.where(mask.bool(), x, preview), mask], dim=1)


class Student(nn.Module):
    """CNN architecture from sequential_cifar_student with a binary head."""

    def __init__(self):
        super().__init__()
        layers = []
        channels = 4
        for width in (32, 64, 96):
            for _ in range(2):
                layers.extend([
                    nn.Conv2d(channels, width, 3, padding=1),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                ])
                channels = width
            layers.append(nn.MaxPool2d(2))
        self.conv = nn.Sequential(*layers)
        self.embedding = nn.Sequential(nn.Flatten(), nn.Linear(96 * 16, 128), nn.ReLU())
        self.classifier = nn.Linear(128, 2)

    def forward(self, x):
        embedding = self.embedding(self.conv(x))
        return embedding, self.classifier(embedding)


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)


def batches(indices, size=BATCH_SIZE):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def fit_student(x, y, device, seed, smoke):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Student().to(device)
    opt = optimizer(model)
    masks = MASKS.to(device)
    for epoch in range(1, (1 if smoke else 20) + 1):
        model.train()
        total = 0.
        for idx in batches(rng.permutation(len(x))):
            images = x[idx].to(device)
            flip = torch.from_numpy(rng.random(len(idx)) < .5).to(device)
            images = torch.where(flip[:, None, None, None], images.flip(-1), images)
            masks_batch = masks[torch.from_numpy(rng.integers(5, size=len(idx))).to(device)]
            _, logits = model(view(images, masks_batch))
            loss = F.cross_entropy(logits, y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        print(f"Student {seed} epoch {epoch}: {total / len(x):.4f}", flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def evaluate_student(model, x, device):
    """Extract the preview representation and every view's frozen student logits."""
    features = np.empty((len(x), 130), dtype=np.float32)
    logits = np.empty((len(x), 5, 2), dtype=np.float32)
    probs = np.empty(len(x), dtype=np.float32)
    masks = MASKS.to(device)
    for idx in batches(np.arange(len(x)), 256):
        images = x[idx].to(device)
        for j, mask in enumerate(masks):
            f, z = model(view(images, mask.expand(len(idx), -1, -1, -1)))
            logits[idx, j] = z.cpu().numpy()
            if j == 0:
                features[idx] = torch.cat([f, z], dim=1).cpu().numpy()
                probs[idx] = z.softmax(dim=1).max(dim=1).values.cpu().numpy()
    return features, logits, probs


def observer_loss(output, correct, kind):
    current = correct[:, 0]
    loss = F.binary_cross_entropy_with_logits(output[:, 0], current)
    if kind == "minimal":
        return loss + F.binary_cross_entropy_with_logits(output[:, 1:], correct[:, 1:])
    if kind == "recovery":
        # Only the applicable conditional outcome is observed for each image:
        # repair if currently wrong, damage if currently correct.
        conditional = torch.where(current[:, None].bool(), output[:, 5:9], output[:, 1:5])
        target = torch.where(current[:, None].bool(), 1 - correct[:, 1:], correct[:, 1:])
        return loss + F.binary_cross_entropy_with_logits(conditional, target)
    return loss


def fit_observer(features, correct, kind, seed, device, smoke):
    # Independent observer initialization and shuffling.
    offset, outputs = {"certainty": (1, 1), "minimal": (2, 5), "recovery": (3, 9)}[kind]
    torch.manual_seed(seed * 10 + offset)
    rng = np.random.default_rng(seed * 10 + offset)
    model = nn.Sequential(nn.Linear(130, 64), nn.ReLU(), nn.Linear(64, outputs)).to(device)
    opt = optimizer(model)
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    y = torch.as_tensor(correct, dtype=torch.float32, device=device)
    for epoch in range(1, (1 if smoke else 25) + 1):
        total = 0.
        for idx in batches(rng.permutation(len(x))):
            idx = torch.from_numpy(idx).to(device)
            loss = observer_loss(model(x[idx]), y[idx], kind)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        print(f"{kind} observer {seed} epoch {epoch}: {total / len(x):.4f}", flush=True)
    return model.eval()


@torch.no_grad()
def predict_observer(model, features, device):
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    return torch.cat([model(x[idx]).sigmoid().cpu() for idx in batches(np.arange(len(x)), 256)]).numpy()


def hash_indices(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def train(data: Path, seed: int, device: str, smoke: bool):
    """Train fresh models for a seed and return validation and test predictions."""
    device = torch.device(device)
    data = Path(data)
    images, labels = load_training(data)
    student_ids, observer_ids, validation_ids, *smoke_ids = split(labels, smoke)

    x = torch.from_numpy(images[student_ids]).float() / 255
    mean = x.mean((0, 2, 3), keepdim=True)
    std = x.std((0, 2, 3), keepdim=True)

    def normalize(raw):
        return (torch.from_numpy(raw).float() / 255 - mean) / std

    model = fit_student((x - mean) / std, torch.from_numpy(binary_labels(labels[student_ids])),
                        device, seed, smoke)
    features, logits, _ = evaluate_student(model, normalize(images[observer_ids]), device)
    correct = logits.argmax(axis=2) == binary_labels(labels[observer_ids])[:, None]
    feature_mean = features.mean(axis=0)
    feature_std = features.std(axis=0)
    feature_std[feature_std < 1e-3] = 1
    features = (features - feature_mean) / feature_std
    observers = {kind: fit_observer(features, correct, kind, seed, device, smoke)
                 for kind in ("certainty", "minimal", "recovery")}

    if smoke:
        test_ids = smoke_ids[0]
        test_images, test_labels = images[test_ids], labels[test_ids]
    else:
        official_images, official_labels = load_batch(data / "test_batch")
        test_ids = np.flatnonzero(np.isin(official_labels, CLASSES))
        test_images, test_labels = official_images[test_ids], official_labels[test_ids]
    ids = np.concatenate([validation_ids, test_ids])
    test = np.arange(len(ids)) >= len(validation_ids)
    y = binary_labels(np.concatenate([labels[validation_ids], test_labels]))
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
    hashes = {name: hash_indices(indices) for name, indices in
              zip(("student", "observer", "validation", "test"),
                  (student_ids, observer_ids, validation_ids, test_ids))}
    return dict(ids=ids, test=test, y=y, pred=logits.argmax(axis=2), p=p, logits=logits[:, 0],
                certainty=certainty, minimal=minimal, recovery=recovery, repair=repair,
                damage=damage, split_hashes=np.asarray(json.dumps(hashes, sort_keys=True)))
