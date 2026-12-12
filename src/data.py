"""Dataset split, leakage checks and a PyTorch Dataset.

Run once:  python -m src.data
"""
import hashlib
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from src import config


def file_hash(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def make_splits():
    """Stratified 70/15/15 split on FILES, before any augmentation (no leakage)."""
    rows = []
    for label, cls in enumerate(config.CLASSES):
        for p in sorted((config.RAW_DIR / cls).glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"path": str(p), "label": label, "hash": file_hash(p)})
    df = pd.DataFrame(rows)

    # exact duplicates would leak between splits -> drop them
    before = len(df)
    df = df.drop_duplicates(subset="hash").reset_index(drop=True)
    print(f"Removed {before - len(df)} exact duplicate files")

    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=config.SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=config.SEED)
    train, val, test = train.assign(split="train"), val.assign(split="val"), test.assign(split="test")
    out = pd.concat([train, val, test]).drop(columns="hash")
    out.to_csv(config.SPLIT_CSV, index=False)
    print(out.groupby(["split", "label"]).size().unstack())
    return out


def load_image(path):
    img = cv2.imread(path)                       # OpenCV loads BGR
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (config.IMG_SIZE, config.IMG_SIZE))
    return img.astype(np.float32) / 255.0        # scale to [0, 1]


def compute_mean_std(df_train):
    """Mean/std from the TRAINING set only (never val/test)."""
    imgs = np.stack([load_image(p) for p in df_train["path"]])
    return imgs.mean(axis=(0, 1, 2)), imgs.std(axis=(0, 1, 2))


class ImageDataset(Dataset):
    def __init__(self, df, mean, std, augment=False):
        self.df, self.mean, self.std, self.augment = df.reset_index(drop=True), mean, std, augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_image(row["path"])
        if self.augment:
            img = self.augment_image(img)
        img = (img - self.mean) / self.std
        x = torch.from_numpy(img.transpose(2, 0, 1)).float()   # HWC -> CHW
        return x, int(row["label"])

    def augment_image(self, img):
        # TODO (Variant B): random horizontal flip, small rotation, brightness change.
        # Hint: use np.random + cv2.flip / cv2.getRotationMatrix2D + cv2.warpAffine.
        # Apply ONLY to training data (augment=True only for the train dataset).
        return img


if __name__ == "__main__":
    make_splits()
    # GIT: commit here -> "Add dataset split with duplicate check and fixed seed"
