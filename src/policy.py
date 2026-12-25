from .predict import *
from .metrics import operating

P = json.loads(Path("configs/p0.json").read_text())
VERSION = P["version"]


def floor_ratio(x):
    # Correct for the bandwidth of triangular Mel filters before estimating white floor.
    power = np.exp(np.asarray(x)).mean(-1) / np.exp(
        np.arange(64) * np.log(1 + 8000 / 700) / 65
    )
    width = np.exp(np.arange(64) * np.log(1 + 8000 / 700) / 65)
    return np.quantile(power, 0.10, axis=-1) / np.average(power, weights=width, axis=-1)


def combine(a, b):
    w = P["plain_weight"]
    return a * w + b * (1 - w)


def bin_key(score, t):
    return str(int(score >= t)) + "_" + str(min(4, int(score * 5)))


def fit():
    y = labels("valid")
    a, b = [Detector(name).batch(get("valid")) for name in ["plain", "standard"]]
    p = combine(a, b)
    pr, rc, ts = precision_recall_curve(y, p)
    f = 2 * pr * rc / (pr + rc + 1e-12)
    i = np.argmax(np.where(rc[:-1] >= P["min_validation_recall"], f[:-1], -1))
    t = float(ts[i])
    bins = {}
    for s, label in zip(p, y):
        m = bins.setdefault(bin_key(s, t), dict(n=0, correct=0))
        m["n"] += 1
        m["correct"] += int((s >= t) == label)
    out = dict(
        version=VERSION, threshold=t, validation=operating(y, p, t), bins=bins, config=P
    )
    print(out)
    Path("models/fusion.json").write_text(json.dumps(out, indent=2))
    Path("models/selected.txt").write_text("fusion")


class Fusion:
    name = "fusion"

    def __init__(self):
        self.meta = json.loads(Path("models/fusion.json").read_text())
        assert self.meta["config"] == P
        self.t = self.meta["threshold"]
        self.a = Detector("plain")
        self.b = Detector("standard")

    def __call__(self, x):
        return combine(self.a(x), self.b(x))

    def batch(self, x):
        return combine(self.a.batch(x), self.b.batch(x))

    def decision(
        self,
        s,
        floor,
        duration=10,
        rms=1,
        clipped=0,
        snr=None,
        secondary=0,
        external=False,
    ):
        raw = "abnormal" if s >= self.t else "normal"
        reasons = []
        if duration < P["min_seconds"]:
            reasons.append("short")
        if rms < P["min_rms"]:
            reasons.append("silent")
        if clipped >= P["clip_rate"]:
            reasons.append("clipped")
        if floor >= P["noise_floor"] or (snr is not None and snr <= 0):
            reasons.append("noise")
        if external:
            reasons.append("domain")
        if raw == "normal" and secondary >= self.b.t:
            reasons.append("disagreement")
        # Held-out-device weak anomalies are sent to review, never auto-failed.
        if not reasons and 0.12 <= s < self.t and secondary >= 0.55:
            reasons.append("weak_anomaly_review_band")
        if not reasons and 0.20 <= s < 0.70:
            reasons.append("borderline_score_review_band")
        m = self.meta["bins"].get(bin_key(s, self.t), dict(n=0, correct=0))
        confidence = (
            (m["correct"] + 1) / (m["n"] + 2) if not reasons and m["n"] >= 20 else None
        )
        if not reasons:
            if confidence is None:
                reasons.append("insufficient_support")
            elif confidence < 0.5:
                reasons.append("low_confidence")
        if reasons:
            confidence = None
        return dict(
            low_confidence=bool(reasons),
            manual_review=bool(reasons),
            status="review" if reasons else raw,
            raw_status=raw,
            anomaly_score=float(s),
            threshold=self.t,
            confidence=confidence,
            confidence_support=m["n"],
            review_reasons=reasons,
            noise_floor=float(floor),
        )


if __name__ == "__main__":
    fit()
