import json, hashlib, os, io, csv
from pathlib import Path
import torch, numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from .prepare import mel

cfg = json.loads(Path("configs/run.json").read_text("utf8"))
root = Path(os.getenv("PUMP_DATA", cfg["data"]))
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)


def rows():
    seen = set()
    for d in ["D04", "D05"]:
        for r in json.loads((root / (d + ".json")).read_text("utf8")):
            if d == "D05" and r["split"] == "train":
                continue
            c = r["condition"]
            split = (
                "external"
                if d == "D05"
                else (
                    "train"
                    if c in cfg["train"]
                    else "valid" if c == cfg["valid"] else "test"
                )
            )
            assert r["sha"] not in seen and (split != "test" or c == cfg["test"])
            seen.add(r["sha"])
            yield dict(
                id=r["case_id"],
                condition=c,
                split=split,
                y=r["ground_truth"]["y"],
                sha=r["sha"],
                source=r["source"],
            )


def path(uid):
    return root / uid[:3] / (uid + ".wav")


def read(b):
    if not b:
        raise ValueError("EMPTY")
    rate, x = wavfile.read(io.BytesIO(b))
    if not len(x) or not 4000 <= rate <= 192000 or len(x) > rate * 120:
        raise ValueError("LENGTH_OR_RATE")
    if x.ndim == 2:
        x = x[:, 0]
    if x.dtype.kind == "i":
        x = x.astype("f") / float(2 ** (8 * x.itemsize - 1))
    elif x.dtype == np.uint8:
        x = (x.astype("f") - 128) / 128
    else:
        x = x.astype("f")
    if not np.isfinite(x).all() or abs(x).max() > 2:
        raise ValueError("INVALID_PCM")
    duration = len(x) / rate
    if rate != 16000:
        g = int(np.gcd(rate, 16000))
        x = resample_poly(x, 16000 // g, rate // g)
    return x, duration, rate


def chunks(x):
    for i in range(0, len(x), 160000):
        a = x[i : i + 160000]
        yield np.pad(a, (0, 160000 - len(a)))


def noise(x, snr, seed=42):
    n = np.random.default_rng(seed).standard_normal(x.shape, dtype="f")
    return x + n * np.sqrt(
        np.mean(x * x, axis=-1, keepdims=True)
        / (np.mean(n * n, axis=-1, keepdims=True) + 1e-15)
    ) * 10 ** (-snr / 20)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def specs(x):
    f = torch.arange(257, device=device) * 31.25
    b = tensor(700 * (np.exp(np.linspace(0, np.log(1 + 8000 / 700), 66)) - 1))[:, None]
    w = torch.minimum(
        (f - b[:-2]) / (b[1:-1] - b[:-2]), (b[2:] - f) / (b[2:] - b[1:-1])
    ).relu()
    s = (
        torch.stft(
            tensor(x),
            512,
            320,
            window=tensor(np.hanning(512)),
            center=False,
            return_complex=True,
        )
        .abs()
        .square()
    )
    return (w @ s[:, :, :496] + 1e-8).log()


def scenario_noise(x, level):
    seed = int.from_bytes(
        hashlib.sha256(x.astype("<f4").tobytes()).digest()[:4], "little"
    )
    return noise(x, level, seed)
