from .policy import *
from .metrics import *


def save(name, data):
    with open("outputs/" + name + ".csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, data[0])
        w.writeheader()
        w.writerows(data)


def summarize(y, p, t, review, blind):
    r = metrics(y, p, t)
    return dict(
        **r,
        review=int(review.sum()),
        blind_review=int(blind.sum()),
        quality_only=int(blind.sum()),
        accepted=int((~review).sum()),
        released_fn=int(((p < t) & (y == 1) & ~review).sum()),
        review_abnormal=int((review & (y == 1)).sum())
    )


def evaluate():
    a = list(rows())
    det = Fusion()
    report = dict(
        version=VERSION,
        model=det.name,
        comparison={},
        noise={},
        domain={},
        sweep=[],
        calibration=det.meta,
    )
    y = labels("test")
    x = get("test")
    results = []
    base = []
    baseline = {}
    for k in ["ae", "plain", "delta", "standard"]:
        m = Detector(k)
        p = m.batch(x)
        baseline[k] = p
        report["comparison"][k] = metrics(y, p, m.t)
        for r, s in zip((r for r in a if r["split"] == "test"), p):
            base.append(
                dict(
                    sample=r["id"],
                    model=k,
                    label=r["y"],
                    score=float(s),
                    threshold=m.t,
                    pred=int(s >= m.t),
                )
            )
    save("baselines", base)
    for key in ["test"] + ["test" + str(i) for i in cfg["snr"]] + ["external"]:
        split = "external" if key == "external" else "test"
        snr = int(key[4:]) if key.startswith("test") and key != "test" else None
        z = get(key)
        p = det.batch(z)
        v = labels(split)
        rs = [r for r in a if r["split"] == split]
        assert len(rs) == len(z)
        qa = get("q" + key)
        floors = floor_ratio(z)
        secondary = det.b.batch(z)
        decisions = [
            det.decision(s, f, 10, *q, snr, b, key == "external")
            for s, f, q, b in zip(p, floors, qa, secondary)
        ]
        review = np.array([d["status"] == "review" for d in decisions])
        blind = np.array(
            [
                bool(
                    set(det.decision(s, f, 10, *q)["review_reasons"])
                    & {"noise", "short", "clipped", "silent"}
                )
                for s, f, q in zip(p, floors, qa)
            ]
        )
        if key == "test":
            clean = p
            report["comparison"]["fusion"] = metrics(y, p, det.t)
            report["sweep"] = [
                operating(y, p, t) for t in sorted([0.1, 0.25, 0.5, 0.7, 0.9, det.t])
            ]
        if key == "external":
            c = np.array([r["condition"] for r in rs])
            for h in sorted(set(c)) + ["source", "target"]:
                idx = np.array([h in j for j in c])
                report["domain"][h] = summarize(
                    v[idx], p[idx], det.t, review[idx], blind[idx]
                )
        else:
            report["noise"][key] = summarize(y, p, det.t, review, blind)
        band = 700 * (np.exp(np.linspace(0, np.log(1 + 8000 / 700), 66)) - 1)
        for i, (r, s, d) in enumerate(zip(rs, p, decisions)):
            flag = int(s >= det.t)
            err = ("FP" if flag else "FN") if flag != r["y"] else ""
            action = {
                "FP": "核对背景声与负载变化",
                "FN": "复听弱异响并核对检修记录",
            }.get(err, "")
            if err and review[i]:
                action = "转人工复核，核对原始录音与标签"
            if err and split == "external":
                action += "；检查域偏移"
            results.append(
                dict(
                    sample=r["id"],
                    group=r["condition"],
                    scenario=key,
                    label=r["y"],
                    score=float(s),
                    secondary=float(secondary[i]),
                    threshold=det.t,
                    pred=flag,
                    error=err,
                    status=d["status"],
                    low_confidence=int(d["low_confidence"]),
                    manual_review=int(d["manual_review"]),
                    reason="|".join(d["review_reasons"]),
                    confidence=d["confidence"],
                    support=d["confidence_support"],
                    floor=d["noise_floor"],
                    clean_score=float(clean[i]) if split == "test" else "",
                    margin=float(s) - det.t,
                    peak_mel_hz=round(band[1 + z[i].mean(1).argmax()]),
                    log_mean=float(z[i].mean()),
                    time_std=float(z[i].std(1).mean()),
                    action=action,
                    source=r["source"],
                )
            )
    save("predictions", results)
    save("badcases", [r for r in results if r["error"]])
    for group in ["comparison", "noise", "domain"]:
        for k, r in report[group].items():
            print(
                k,
                *[
                    round(r.get(i, -1), 4)
                    for i in "auc ap precision recall f1 tn fp fn tp review blind_review".split()
                ]
            )
    Path("outputs/report.json").write_text(json.dumps(report, allow_nan=False), "utf8")


if __name__ == "__main__":
    evaluate()
