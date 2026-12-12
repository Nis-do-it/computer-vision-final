"""Your OWN training loop (no fit(), no trainers).

Usage:
    python -m src.train --name baseline
    python -m src.train --name bn --bn
    python -m src.train --name aug --augment
"""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import config
from src.data import ImageDataset, compute_mean_std
from src.model import SimpleCNN, count_parameters


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, optimizer=None):
    """One pass over loader. If optimizer is given -> train, else -> evaluate.
    returns (average loss, accuracy)."""
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            # TODO: 1) logits = model(x)  2) loss = loss_fn(logits, y)
            #       3) if training: optimizer.zero_grad(); loss.backward(); optimizer.step()
            #       4) accumulate loss * batch_size, correct predictions (argmax), and n
            raise NotImplementedError
    return total_loss / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--bn", action="store_true")
    ap.add_argument("--augment", action="store_true")
    args = ap.parse_args()

    set_seed(config.SEED)
    df = pd.read_csv(config.SPLIT_CSV)
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    mean, std = compute_mean_std(train_df)
    np.save(config.MODELS_DIR / "norm_stats.npy", np.stack([mean, std]))

    train_loader = DataLoader(ImageDataset(train_df, mean, std, augment=args.augment),
                              batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(ImageDataset(val_df, mean, std), batch_size=config.BATCH_SIZE)

    model = SimpleCNN(use_bn=args.bn)
    print("Trainable parameters:", count_parameters(model))
    loss_fn = nn.CrossEntropyLoss()
    # TODO: choose an optimizer (e.g. torch.optim.Adam(model.parameters(), lr=config.LR))
    optimizer = None

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val = 0.0
    for epoch in range(config.EPOCHS):
        tl, ta = run_epoch(model, train_loader, loss_fn, optimizer)
        vl, va = run_epoch(model, val_loader, loss_fn)
        for k, v in zip(history, (tl, ta, vl, va)):
            history[k].append(v)
        print(f"epoch {epoch+1:02d} | train {tl:.3f}/{ta:.3f} | val {vl:.3f}/{va:.3f}")
        if va > best_val:   # keep the best checkpoint by VALIDATION accuracy
            best_val = va
            torch.save(model.state_dict(), config.MODELS_DIR / f"{args.name}.pt")

    json.dump(history, open(config.RESULTS_DIR / f"{args.name}_history.json", "w"))
    # GIT: commit after the baseline run -> "Train baseline CNN (val acc = X)"
    # GIT: commit after each variant   -> "Add batch norm variant and results"


if __name__ == "__main__":
    main()
