from .legacy import *
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)


def get(split):
    return np.load("cache/" + split + ".npy", mmap_mode="c")


def labels(split):
    return np.array([r["y"] for r in rows() if r["split"] == split])


def cnn():
    layers = []
    for i, j in [(1, 16), (16, 32), (32, 48), (48, 64)]:
        layers.extend([nn.Conv2d(i, j, 3, 2, 1), nn.BatchNorm2d(j), nn.SiLU()])
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1)
    ).to(device)


def transform(x, mode):
    if mode == "plain":
        return (x - 1) / 4
    if mode == "delta":
        return (x - x.mean(-1, keepdim=True)) / 2
    return (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-5)


def classify(net, x, mode):
    return net(transform(x, mode)[:, None]).flatten()


def threshold(y, p):
    a, b, t = precision_recall_curve(y, p)
    f = 2 * a * b / (a + b + 1e-9)
    return float(t[f[:-1].argmax()])


def quality(y, p):
    return float(roc_auc_score(y, p) + average_precision_score(y, p))


def mask(x):
    x = x.clone()
    for _ in range(2):
        i = np.random.randint(59)
        j = np.random.randint(455)
        x[:, i : i + 5] = x.mean()
        x[:, :, j : j + 40] = x.mean()
    return x
