"""Shared MobileNet-style network from the classification and verification notebooks.

The layer names retain compatibility with the original state dictionaries. Inputs
are RGB tensors in [0, 1] with shape (batch, 3, 32, 32). Verification uses the
5120-dimensional backbone features; the center-loss head was not trained by the
notebooks' classification loss and is retained only for checkpoint compatibility.
"""

import torch
from torch import nn


class Block(nn.Module):
    """Inverted bottleneck with the notebooks' learned convolutional shortcut."""

    def __init__(self, in_channel, out_channel, t, stride=1):
        super().__init__()
        self.is2 = stride == 2
        expanded = t * in_channel
        self.batch_norm = nn.BatchNorm2d(out_channel)
        self.shortcut = nn.Conv2d(in_channel, out_channel, 3, padding=1, bias=False)
        self.batch_norm3 = nn.BatchNorm2d(out_channel)
        self.layers = nn.Sequential(
            nn.Conv2d(in_channel, expanded, 1, bias=False),
            nn.BatchNorm2d(expanded),
            nn.ReLU(),
            nn.Conv2d(expanded, expanded, 3, stride=stride, padding=1,
                      groups=expanded, bias=False),
            nn.BatchNorm2d(expanded),
            nn.ReLU(),
            nn.Conv2d(expanded, out_channel, 1, bias=False),
            self.batch_norm,
        )

    def forward(self, x):
        output = self.layers(x)
        if self.is2:
            return output
        return output + self.batch_norm3(self.shortcut(x))


class MobileNetV2(nn.Module):
    def __init__(self, feat_dim=2000, num_classes=2300):
        super().__init__()
        layers = [
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 16, 1, bias=False),
            nn.BatchNorm2d(16),
        ]
        blocks = [
            (16, 24, 6, 1), (24, 24, 6, 1), (24, 32, 6, 1),
            (32, 32, 6, 1), (32, 32, 6, 1), (32, 64, 6, 2),
            (64, 64, 6, 1), (64, 64, 6, 1), (64, 64, 6, 2),
            (64, 96, 6, 1), (96, 96, 6, 1), (96, 96, 6, 1),
        ]
        layers.extend(Block(*config) for config in blocks)
        layers.append(nn.Dropout(0.2))
        layers.extend(Block(*config) for config in [
            (96, 160, 6, 2), (160, 160, 6, 1),
            (160, 160, 6, 1), (160, 320, 1, 2),
        ])
        layers.extend([
            nn.Conv2d(320, 1280, 1, bias=False),
            nn.BatchNorm2d(1280),
            nn.ReLU(),
            nn.AvgPool2d(3, stride=1, padding=1),
            nn.Flatten(),
        ])
        self.linear_label = nn.Linear(5120, num_classes)
        self.linear_closs = nn.Linear(5120, feat_dim, bias=False)
        self.relu_closs = nn.ReLU(inplace=True)
        self.layers = nn.Sequential(*layers)

    def encode(self, x):
        """Return backbone features used for cosine-similarity verification."""
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32):
            raise ValueError("Expected RGB images of shape (batch, 3, 32, 32).")
        return self.layers(x)

    def forward(self, x):
        features = self.encode(x)
        return self.relu_closs(self.linear_closs(features)), self.linear_label(features)


def init_weights(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_normal_(module.weight)


def load_checkpoint(path, device="cpu"):
    """Load a new training checkpoint or an original notebook state dictionary."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    model = MobileNetV2(
        feat_dim=state["linear_closs.weight"].shape[0],
        num_classes=state["linear_label.weight"].shape[0],
    )
    model.load_state_dict(state)
    model.to(device)
    metadata = checkpoint if "model_state_dict" in checkpoint else {}
    return model, metadata
