from .predict import *
from .metrics import *


def evaluate():
    a = list(rows())
    report = dict(comparison={}, noise={}, domain={}, sweep=[], features={})
    y = labels("test")
    x = get("test")
    det = Detector()
    for k in ["ae", "plain", "delta", "standard"]:
        m = Detector(k)
        r = metrics(y, m.batch(x), m.t)
        report["comparison"][k] = r
        print(k, {i: round(j, 5) for i, j in r.items() if i != "roc"})
    report["model"] = det.name
    results = []
    for key in ["test"] + ["test" + str(i) for i in cfg["snr"]] + ["external"]:
        z = get(key)
        p = det.batch(z)
        rs = [
            r for r in a if r["split"] == ("external" if key == "external" else "test")
        ]
        for r, s in zip(rs, p):
            flag = int(s >= det.t)
            results.append(
                dict(
                    sample=r["id"],
                    group=r["condition"],
                    scenario=key,
                    label=r["y"],
                    score=float(s),
                    pred=flag,
                    error=("FP" if flag else "FN") if flag != r["y"] else "",
                )
            )
        if key == "external":
            c = np.array([r["condition"] for r in rs])
            v = labels(key)
            for h in sorted(set(c)) + ["source", "target"]:
                idx = np.array([h in j for j in c])
                report["domain"][h] = metrics(v[idx], p[idx], det.t)
        else:
            report["noise"][key] = metrics(y, p, det.t)
        if key == "test":
            report["sweep"] = [
                operating(y, p, t) for t in sorted([0.1, 0.3, 0.5, 0.7, 0.9, det.t])
            ]
            for label in [0, 1]:
                u = z[y == label]
                report["features"][label] = dict(
                    mean=u.mean((0, 2)).tolist(), temporal_std=float(u.std(2).mean())
                )
    for file, records in [
        ("predictions", results),
        ("badcases", [r for r in results if r["error"]]),
    ]:
        with open("outputs/" + file + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, results[0])
            w.writeheader()
            w.writerows(records)
    Path("outputs/report.json").write_text(
        json.dumps(report, ensure_ascii=False), "utf8"
    )


if __name__ == "__main__":
    evaluate()
