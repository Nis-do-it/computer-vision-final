"""Plots and metrics. Run after training:
    python -m src.evaluate --name baseline [--bn]
Use the TEST set only for your final selected model (not for choosing between models!).
"""
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader

from src import config
from src.data import ImageDataset
from src.model import SimpleCNN


def plot_learning_curves(names):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n in names:
        h = json.load(open(config.RESULTS_DIR / f"{n}_history.json"))
        ax[0].plot(h["train_loss"], label=f"{n} train"); ax[0].plot(h["val_loss"], "--", label=f"{n} val")
        ax[1].plot(h["train_acc"], label=f"{n} train"); ax[1].plot(h["val_acc"], "--", label=f"{n} val")
    ax[0].set_title("Loss"); ax[1].set_title("Accuracy")
    for a in ax: a.set_xlabel("epoch"); a.legend()
    plt.tight_layout(); plt.savefig(config.RESULTS_DIR / "learning_curves.png", dpi=150)


def predict_all(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.extend(model(x).argmax(1).tolist()); ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--bn", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(config.SPLIT_CSV)
    test_df = df[df.split == "test"].reset_index(drop=True)
    mean, std = np.load(config.MODELS_DIR / "norm_stats.npy")
    model = SimpleCNN(use_bn=args.bn)
    model.load_state_dict(torch.load(config.MODELS_DIR / f"{args.name}.pt"))
    y, p = predict_all(model, DataLoader(ImageDataset(test_df, mean, std), batch_size=64))

    print(f"Test accuracy: {(y == p).mean():.4f}")
    print(classification_report(y, p, target_names=config.CLASSES))
    ConfusionMatrixDisplay(confusion_matrix(y, p), display_labels=config.CLASSES).plot(xticks_rotation=45)
    plt.tight_layout(); plt.savefig(config.RESULTS_DIR / f"{args.name}_confusion.png", dpi=150)

    # TODO: save a grid of example predictions: ~8 correct and ~8 WRONG test images with
    #       true vs predicted label (use test_df["path"][wrong_idx] and cv2.imread / plt.imshow).
    # TODO (analysis for report): which classes get confused, and why? (e.g. glass vs plastic)
    # GIT: commit here -> "Add test evaluation, confusion matrix and example predictions"


if __name__ == "__main__":
    plot_learning_curves(["baseline", "bn", "aug"])   # edit to the models you trained
    main()
