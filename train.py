"""Entrena la red de valor con aprendizaje supervisado (regresión, pérdida MSE).

Ejemplo:
  python train.py --data data/selfplay.npz --epochs 20 --out models/value_net.pt
  python train.py --data data/a.npz data/b.npz --epochs 30     # varios conjuntos
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from chess_ai.data import load_dataset
from chess_ai.model import ValueNet, save_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--hidden", type=int, nargs="+", default=[512, 256, 64])
    p.add_argument("--out", default="models/value_net.pt")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parts = [load_dataset(f) for f in a.data]
    X = np.concatenate([x for x, _ in parts])
    y = np.concatenate([t for _, t in parts])
    idx = np.random.permutation(len(X))
    n_val = max(1, int(len(X) * a.val_split))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    print(f"Posiciones: {len(X)}  (entrenamiento {len(tr_idx)}, validación {n_val})  dispositivo: {device}")

    train_dl = DataLoader(TensorDataset(torch.from_numpy(X[tr_idx]), torch.from_numpy(y[tr_idx])),
                          batch_size=a.batch, shuffle=True)
    val_dl = DataLoader(TensorDataset(torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx])),
                        batch_size=4096)

    model = ValueNet(hidden=a.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.MSELoss()

    # pérdida de referencia: predecir siempre la media (lo que haría un modelo que no aprende nada)
    baseline = float(np.mean((y[val_idx] - y[tr_idx].mean()) ** 2))
    print(f"MSE de referencia (predecir la media): {baseline:.4f}")

    history, best_val = [], float("inf")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device).float(), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(tr_idx)
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = sum(loss_fn(model(xb.to(device).float()), yb.to(device)).item() * len(xb)
                           for xb, yb in val_dl) / n_val
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss})
        mark = ""
        if val_loss < best_val:
            best_val = val_loss
            save_model(model.cpu(), a.out, {"epoch": epoch, "val_loss": val_loss, "data": a.data})
            model.to(device)
            mark = "  <- guardado"
        print(f"Época {epoch:3d}/{a.epochs}  train {tr_loss:.4f}  val {val_loss:.4f}  ({time.time() - t0:.1f}s){mark}")

    hist_path = os.path.splitext(a.out)[0] + "_history.json"
    with open(hist_path, "w") as f:
        json.dump({"baseline_mse": baseline, "history": history}, f, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ep = [h["epoch"] for h in history]
        plt.figure(figsize=(7, 4))
        plt.plot(ep, [h["train_loss"] for h in history], label="entrenamiento")
        plt.plot(ep, [h["val_loss"] for h in history], label="validación")
        plt.axhline(baseline, ls="--", c="gray", label="referencia (media)")
        plt.xlabel("época"); plt.ylabel("MSE"); plt.title("Curva de aprendizaje"); plt.legend(); plt.tight_layout()
        png = os.path.splitext(a.out)[0] + "_curve.png"
        plt.savefig(png, dpi=120)
        print(f"Curva de aprendizaje: {png}")
    except ImportError:
        pass
    print(f"Mejor MSE de validación: {best_val:.4f}  ->  modelo en {a.out}")


if __name__ == "__main__":
    main()
