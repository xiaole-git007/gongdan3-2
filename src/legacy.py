from .data import *
from torch import nn
def network():
    return nn.Sequential(
        nn.Conv2d(1, 12, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(12, 24, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(24, 8, 3, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(8, 24, 4, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(24, 12, 4, 2, 1),
        nn.ReLU(),
        nn.ConvTranspose2d(12, 1, 4, 2, 1),
    ).to(device)


def score(net, x):
    return (net(x) - x).square().mean((1, 2, 3))



