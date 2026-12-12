"""Inference demo:  python -m src.predict path/to/image.jpg --name bn --bn"""
import argparse
import numpy as np
import torch

from src import config
from src.data import load_image
from src.model import SimpleCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--bn", action="store_true")
    args = ap.parse_args()

    mean, std = np.load(config.MODELS_DIR / "norm_stats.npy")
    model = SimpleCNN(use_bn=args.bn)
    model.load_state_dict(torch.load(config.MODELS_DIR / f"{args.name}.pt"))
    model.eval()

    # TODO: load_image -> normalize with mean/std -> to tensor (1, 3, H, W) ->
    #       forward -> softmax -> print the top-3 classes with probabilities.
    raise NotImplementedError
    # GIT: commit here -> "Add inference script"


if __name__ == "__main__":
    main()
