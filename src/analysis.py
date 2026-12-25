from .predict import *


def run():
    rs = [r for r in rows() if r["split"] == "test"]
    y = labels("test")
    normal = [r for r in rs if not r["y"]]
    ab = [r for r in rs if r["y"]]

    def pcm(r):
        return wavfile.read(path(r["id"]))[1].astype("f") / 32768

    d = Detector()
    a = np.stack([pcm(r) for r in ab])
    b = np.stack(
        [
            pcm(r)
            for r in np.random.default_rng(42).choice(normal, len(a), replace=False)
        ]
    )
    findings = {}
    for dur in [0, 1, 3, 5, 10]:
        z = b.copy()
        i = int((10 - dur) * 8000)
        z[:, i : 160000 - i] = a[:, i : 160000 - i]
        p = np.concatenate([d(specs(z[j : j + 16])) for j in range(0, len(z), 16)])
        findings[dur] = int(sum(p >= d.t))
    x = get("test")
    p = d.batch(x)
    g = {}
    for k, u in {
        "TP": (y == 1) & (p >= d.t),
        "FN": (y == 1) & (p < d.t),
        "FP": (y == 0) & (p >= d.t),
        "TN": (y == 0) & (p < d.t),
    }.items():
        g[k] = [float(x[u].mean()), float(x[u].std(2).mean()), float(np.median(p[u]))]
    bins = 700 * (np.exp(np.linspace(0, np.log(1 + 8000 / 700), 66)) - 1)
    diff = x[y == 1].mean((0, 2)) - x[y == 0].mean((0, 2))
    out = dict(
        inserted_seconds_detected=findings,
        logmel_std_median=g,
        top_bands=[
            (round(bins[i + 1]), float(diff[i])) for i in abs(diff).argsort()[-5:]
        ],
    )
    print(out)
    Path("outputs/weak.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
