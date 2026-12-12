"""PART B - your own CNN. Baseline + variants share this class."""
import torch
import torch.nn as nn

from src import config


class SimpleCNN(nn.Module):
    def __init__(self, use_bn=False, num_classes=len(config.CLASSES)):
        super().__init__()
        # TODO: baseline = 3 x [Conv3x3 -> (BatchNorm if use_bn) -> ReLU -> MaxPool2x2]
        #       with 16, 32, 64 filters (padding=1), then Flatten -> Linear(?, 128)
        #       -> ReLU -> Dropout -> Linear(128, num_classes)
        # Work out the flatten size by hand: 96 -> 48 -> 24 -> 12, so 64 * 12 * 12.
        # Do NOT add Softmax here: CrossEntropyLoss already includes it.
        # Name the first conv layer self.conv1 (visualize.py needs it).
        raise NotImplementedError

    def forward(self, x):
        # TODO
        raise NotImplementedError


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_layer_shapes(model, input_size=(1, 3, config.IMG_SIZE, config.IMG_SIZE)):
    """Prints each layer's output shape for the report. Run after model is built."""
    hooks = []
    for name, layer in model.named_modules():
        if len(list(layer.children())) == 0:
            hooks.append(layer.register_forward_hook(
                lambda m, i, o, n=name: print(f"{n:<20}{type(m).__name__:<14}{tuple(o.shape)}")))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_size))
    for h in hooks:
        h.remove()
    print("Trainable parameters:", count_parameters(model))


if __name__ == "__main__":
    print_layer_shapes(SimpleCNN(use_bn=False))
    # GIT: commit here -> "Add baseline CNN architecture with parameter count"
    # TIP: verify your hand-calculated parameter count matches the printed one.
