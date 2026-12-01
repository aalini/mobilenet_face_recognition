"""Shared training, evaluation, classification, and cosine verification loops."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def _classify_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    previous_mode = model.training
    model.train(training)
    loss_sum = correct = total = 0
    criterion = nn.CrossEntropyLoss()
    try:
        with torch.set_grad_enabled(training):
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                logits = model(images)[1]
                loss = criterion(logits, labels)
                if training:
                    loss.backward()
                    optimizer.step()
                count = labels.numel()
                total += count
                loss_sum += loss.item() * count
                correct += (logits.argmax(dim=1) == labels).sum().item()
    finally:
        model.train(previous_mode)
    if total == 0:
        raise ValueError("Cannot train or evaluate an empty data loader.")
    return {"loss": loss_sum / total, "accuracy": correct / total}


def train_epoch(model, loader, optimizer, device):
    return _classify_epoch(model, loader, device, optimizer)


def test_classify(model, loader, device):
    return _classify_epoch(model, loader, device)


def train(model, train_loader, val_loader, optimizer, scheduler, device, epochs,
          checkpoint_dir, class_to_idx, start_epoch=0):
    """Train for `epochs` additional epochs, saving resumable checkpoints."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(start_epoch, start_epoch + epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, device)
        val_metrics = test_classify(model, val_loader, device)
        scheduler.step(val_metrics["loss"])
        print(f"Epoch {epoch + 1}: train loss={train_metrics['loss']:.4f}, "
              f"accuracy={train_metrics['accuracy']:.4f}; "
              f"validation loss={val_metrics['loss']:.4f}, "
              f"accuracy={val_metrics['accuracy']:.4f}")
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch + 1,
            "class_to_idx": class_to_idx,
        }, checkpoint_dir / f"epoch_{epoch + 1}.pth")
        history.append({"epoch": epoch + 1, "train": train_metrics, "validation": val_metrics})
    return history


@torch.no_grad()
def predict_classify(model, loader, device, classes):
    previous_mode = model.training
    model.eval()
    results = []
    try:
        for images, names in loader:
            predictions = model(images.to(device))[1].argmax(dim=1).cpu().tolist()
            results.extend((name, classes[index]) for name, index in zip(names, predictions))
    finally:
        model.train(previous_mode)
    return results


@torch.no_grad()
def predict_verify(model, loader, device, trials, resolved_names):
    """Encode each referenced image once and score trials in their original order."""
    previous_mode = model.training
    model.eval()
    features = {}
    try:
        for images, names in loader:
            outputs = F.normalize(model.encode(images.to(device)), dim=1).cpu()
            features.update(zip(names, outputs))
    finally:
        model.train(previous_mode)
    return [
        (f"{first} {second}", torch.dot(features[resolved_names[first]],
                                       features[resolved_names[second]]).item())
        for first, second, _ in trials
    ]


def test_verify(model, loader, device, trials, resolved_names, threshold=0.5):
    """Return cosine scores and, for labeled trials, accuracy at a given threshold."""
    results = predict_verify(model, loader, device, trials, resolved_names)
    metrics = {}
    if all(label is not None for _, _, label in trials):
        correct = sum(int(score >= threshold) == trial[2]
                      for (_, score), trial in zip(results, trials))
        metrics = {"accuracy": correct / len(trials), "threshold": threshold}
    return results, metrics
