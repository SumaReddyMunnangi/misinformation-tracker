"""
training/train.py
==================
Training loop for all three GNN architectures.
Supports:
  - Early stopping
  - Per-epoch metrics (loss, accuracy, F1)
  - Model checkpoint saving
  - Comparison summary table across models
"""

import os
import time
import json

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
from torch_geometric.data import Data

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.gnn_models import build_model


def _load_cfg(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


# ── training loop ─────────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = None
        self.counter   = 0
        self.triggered = False

    def step(self, val_loss: float) -> bool:
        if self.best is None or val_loss < self.best - self.min_delta:
            self.best    = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


def train_one_epoch(model, data, optimizer, device):
    model.train()
    optimizer.zero_grad()
    out  = model(data.x.to(device), data.edge_index.to(device))
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask].to(device))
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, mask, device):
    model.eval()
    out   = model(data.x.to(device), data.edge_index.to(device))
    y_hat = out[mask].argmax(dim=1).cpu().numpy()
    y_true = data.y[mask].cpu().numpy()
    loss  = F.cross_entropy(
        out[mask], data.y[mask].to(device)
    ).item()
    acc  = accuracy_score(y_true, y_hat)
    f1   = f1_score(y_true, y_hat, average="macro", zero_division=0)
    return loss, acc, f1, y_true, y_hat


# ── train single model ────────────────────────────────────────────────────────

def train_model(arch: str, data: Data, cfg: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Training {arch.upper()} on {device}")
    print(f"{'='*60}")

    mc = cfg["model"]
    tc = cfg["training"]

    model = build_model(
        arch,
        in_channels=data.x.shape[1],
        hidden=mc["hidden_channels"],
        out_channels=data.num_classes,
        num_layers=mc["num_layers"],
        dropout=mc["dropout"],
        heads=mc["heads"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=tc["lr"],
        weight_decay=tc["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=30, gamma=0.5
    )

    stopper = EarlyStopping(patience=tc["patience"])
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_val_loss = float("inf")
    best_state = None

    t0 = time.time()
    for epoch in range(1, tc["epochs"] + 1):
        tr_loss = train_one_epoch(model, data, optimizer, device)
        vl_loss, vl_acc, vl_f1, _, _ = evaluate(model, data, data.val_mask, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)
        history["val_f1"].append(vl_f1)

        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_state    = {k: v.cpu().clone()
                             for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | "
                  f"Train Loss {tr_loss:.4f} | "
                  f"Val Loss {vl_loss:.4f} | "
                  f"Val Acc {vl_acc:.3f} | "
                  f"Val F1 {vl_f1:.3f}")

        if stopper.step(vl_loss):
            print(f"  Early stopping at epoch {epoch}.")
            break

    elapsed = time.time() - t0
    print(f"  Training time: {elapsed:.1f}s")

    # ── test evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    _, test_acc, test_f1, y_true, y_pred = evaluate(
        model, data, data.test_mask, device
    )
    report = classification_report(
        y_true, y_pred,
        target_names=["credible", "suspicious", "misinfo"],
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    print(f"\n  ── Test Results ──────────────────────────────")
    print(f"  Accuracy: {test_acc:.4f}  |  Macro-F1: {test_f1:.4f}")
    print("\n" + report)

    # ── save model ────────────────────────────────────────────────────────────
    models_dir = cfg["evaluation"]["models_dir"]
    os.makedirs(models_dir, exist_ok=True)
    ckpt_path = os.path.join(models_dir, f"{arch}_best.pt")
    torch.save(best_state, ckpt_path)
    print(f"  Saved model → {ckpt_path}")

    return {
        "arch":      arch,
        "test_acc":  round(test_acc, 4),
        "test_f1":   round(test_f1, 4),
        "best_val_loss": round(best_val_loss, 4),
        "history":   history,
        "report":    report,
        "confusion_matrix": cm,
        "n_params":  n_params,
        "elapsed_s": round(elapsed, 1),
        "model":     model,
        "y_true":    y_true.tolist(),
        "y_pred":    y_pred.tolist(),
    }


# ── train all models ──────────────────────────────────────────────────────────

def train_all(data: Data, cfg_path: str = "config.yaml") -> list:
    cfg = _load_cfg(cfg_path)
    torch.manual_seed(cfg["training"]["seed"])

    results = []
    for arch in ["gcn", "sage", "gat"]:
        res = train_model(arch, data, cfg)
        results.append(res)

    # ── comparison table ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  MODEL COMPARISON")
    print("="*60)
    print(f"  {'Model':<12} {'Test Acc':>10} {'Test F1':>10} {'Params':>10}")
    print("  " + "-"*46)
    for r in results:
        print(f"  {r['arch'].upper():<12} "
              f"{r['test_acc']:>10.4f} "
              f"{r['test_f1']:>10.4f} "
              f"{r['n_params']:>10,}")

    # Save summary
    summary = [{
        k: v for k, v in r.items()
        if k not in ("model", "history", "report", "y_true", "y_pred")
    } for r in results]
    out_dir = cfg["evaluation"]["models_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return results


if __name__ == "__main__":
    data = torch.load("data/graphs/pyg_data.pt")
    results = train_all(data)
