"""Robustness tests: how does accuracy change when images are degraded?"""
import cv2
import numpy as np


def blur(img, k=7):
    return cv2.GaussianBlur(img, (k, k), 0)


def brightness(img, factor=0.5):
    return np.clip(img * factor, 0, 1)


def noise(img, sigma=0.1, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape).astype(np.float32), 0, 1)


def rotate(img, angle=30):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))


# TODO: for each perturbation, apply it to every TEST image (before normalization),
#       compute accuracy, and make a bar chart: clean vs blur vs dark vs noise vs rotated.
# TODO: also test your own phone photos (put them in data/phone_test/<class>/).
# TODO (analysis): which degradation hurts most, and why do you think so?
# GIT: commit here -> "Add robustness tests and phone photo evaluation"
