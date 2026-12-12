"""PART A - CNN forward pass with ONLY Python/NumPy (Level 5).

Rules: no torch / cv2 / scipy convolution inside the functions below.
Fill in every TODO yourself, then run:  python -m src.part_a_numpy_cnn
"""
import numpy as np


def conv2d(x, kernels, bias, stride=1, padding=0):
    """x: (C_in, H, W)   kernels: (C_out, C_in, kH, kW)   bias: (C_out,)
    returns (C_out, H_out, W_out).
    Hint: H_out = (H + 2*padding - kH) // stride + 1
    Steps: pad x with np.pad -> loop over output channel, row, col ->
    take the patch -> multiply with the kernel elementwise -> sum -> add bias.
    """
    raise NotImplementedError  # TODO


def relu(x):
    # TODO: replace negatives with 0 (np.maximum)
    raise NotImplementedError


def max_pool(x, size=2, stride=2):
    """x: (C, H, W). Take the max of each size x size window, per channel."""
    raise NotImplementedError  # TODO


def flatten(x):
    # TODO: (C, H, W) -> 1D vector
    raise NotImplementedError


def dense(x, W, b):
    """x: (N_in,)  W: (N_out, N_in)  b: (N_out,) -> (N_out,)"""
    raise NotImplementedError  # TODO


def softmax(z):
    # TODO: subtract z.max() first for numerical stability, then exp / sum
    raise NotImplementedError


def cross_entropy(probs, true_label):
    # TODO: -log(probability of the true class); add a tiny epsilon to avoid log(0)
    raise NotImplementedError


def sanity_check_against_torch(x, kernels, bias):
    """Verification only (allowed): compare YOUR conv with PyTorch's."""
    import torch
    import torch.nn.functional as F
    mine = conv2d(x, kernels, bias, stride=1, padding=1)
    ref = F.conv2d(torch.tensor(x[None]), torch.tensor(kernels), torch.tensor(bias), padding=1)[0].numpy()
    print("conv2d matches PyTorch:", np.allclose(mine, ref, atol=1e-5))


def main():
    rng = np.random.default_rng(0)
    x = rng.random((1, 8, 8)).astype(np.float32)             # tiny 1-channel "image"
    kernels = rng.standard_normal((4, 1, 3, 3)).astype(np.float32)
    bias = np.zeros(4, dtype=np.float32)

    a = conv2d(x, kernels, bias, stride=1, padding=1);  print("conv:", a.shape)
    a = relu(a);                                         print("relu:", a.shape)
    a = max_pool(a);                                     print("pool:", a.shape)
    a = flatten(a);                                      print("flatten:", a.shape)
    W = rng.standard_normal((3, a.size)).astype(np.float32) * 0.1
    z = dense(a, W, np.zeros(3, dtype=np.float32));      print("logits:", z)
    p = softmax(z);                                      print("probs:", p, "sum =", p.sum())
    print("loss:", cross_entropy(p, true_label=0))

    sanity_check_against_torch(x, kernels, bias)
    # TODO: save plots of the input, each feature map and the probabilities to results/
    #       and write 1-2 sentences per stage explaining what it does (for your report/demo).


if __name__ == "__main__":
    main()
    # GIT: commit after EACH function works -> e.g. "Part A: implement conv2d", "Part A: add pooling and softmax"
