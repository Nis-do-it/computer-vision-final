"""Learned filters and intermediate feature maps (required for Part B)."""
import matplotlib.pyplot as plt
import numpy as np
import torch

from src import config


def plot_first_layer_filters(model):
    w = model.conv1.weight.detach().cpu().numpy()          # (out, 3, k, k)
    n = w.shape[0]
    fig, axes = plt.subplots(2, n // 2, figsize=(n, 3))
    for ax, f in zip(axes.ravel(), w):
        f = (f - f.min()) / (f.max() - f.min() + 1e-8)     # scale to [0,1] for display
        ax.imshow(f.transpose(1, 2, 0)); ax.axis("off")
    plt.savefig(config.RESULTS_DIR / "learned_filters.png", dpi=150)


def plot_feature_maps(model, x, layer):
    """x: one normalized image tensor (1, 3, H, W); layer: a module, e.g. model.conv1.
    TODO: register a forward hook on `layer` to capture its output, run the model,
    then plot each channel of the captured output as a grayscale image grid.
    Hint: layer.register_forward_hook(lambda m, i, o: store.append(o))
    Do this for an early AND a deep layer and describe the difference in your report.
    """
    raise NotImplementedError


# GIT: commit here -> "Add learned filter and feature map visualizations"
