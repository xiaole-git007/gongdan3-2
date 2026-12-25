from .data import *
from scipy.fft import dct


def visual(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::320]
    s = np.log(1e-8 + abs(np.fft.rfft(frames * np.hanning(512), axis=1).T) ** 2)
    m = mel(x)

    def pack(a):
        lo, hi = np.percentile(a, [1, 99])
        return ((a - lo) * 255 / (hi - lo + 1e-8)).clip(0, 255).astype("uint8").tolist()

    w = x.reshape(800, 200)
    return dict(
        wave=np.stack([w.min(1), w.max(1)], 1).round(6).tolist(),
        mel=pack(m),
        stft=pack(s),
        mfcc=pack(dct(m, axis=0, norm="ortho")[1:21]),
        peak_hz=float(np.exp(s).mean(1)[1:].argmax() + 1) * 31.25,
    )
