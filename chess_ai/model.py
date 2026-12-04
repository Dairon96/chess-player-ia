"""Red neuronal de valor: aprende a estimar qué tan buena es una posición.

Entrada: vector de 773 características (ver encoding.py).
Salida: un número en [-1, 1]  (+1 = gana quien mueve, -1 = pierde, 0 = tablas).
"""

import torch
import torch.nn as nn

from .encoding import NUM_FEATURES


class ValueNet(nn.Module):
    def __init__(self, hidden=(512, 256, 64), dropout=0.1):
        super().__init__()
        layers, prev = [], NUM_FEATURES
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.hidden = tuple(hidden)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def save_model(model: ValueNet, path: str, extra: dict | None = None):
    torch.save({"state_dict": model.state_dict(), "hidden": model.hidden, "extra": extra or {}}, path)


def load_model(path: str, device="cpu") -> ValueNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ValueNet(hidden=ckpt["hidden"], dropout=0.0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model.to(device)
