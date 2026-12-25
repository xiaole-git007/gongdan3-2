"""Recompute tables from serialized predictions without calling model evaluation code."""

import csv, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def read(name):
    with open("outputs/" + name + ".csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def verify():
    report = json.loads(Path("outputs/report.json").read_text())
    a = read("predictions")
    base = read("baselines")
    assert len(a) == 6890 and len(base) == 4552
    assert len({(r["scenario"], r["sample"]) for r in a}) == len(a)
    split = {r["id"]: r for r in read("split")}
    assert len(split) == len({r["sha"] for r in split.values()}) == 5405
    assert read("badcases") == [r for r in a if r["label"] != r["pred"]]
    for r in a + base:
        z = split[r["sample"]]
        assert r["label"] == z["y"] and z["split"] == (
            "external" if r.get("scenario") == "external" else "test"
        )
        assert int(float(r["score"]) >= float(r["threshold"])) == int(r["pred"])
        if "error" in r:
            assert r["error"] == (
                "" if r["label"] == r["pred"] else "FP" if r["pred"] == "1" else "FN"
            )
            assert r["group"] == z["condition"]
    proof = []
    for group in ["comparison", "noise", "domain"]:
        for k, m in report[group].items():
            if group == "comparison" and k != "fusion":
                rows = [r for r in base if r["model"] == k]
            elif group == "domain":
                rows = [r for r in a if k in r["group"]]
            else:
                rows = [
                    r for r in a if r["scenario"] == ("test" if k == "fusion" else k)
                ]
            assert len({r["sample"] for r in rows}) == len(rows) == m["n"]
            y = np.array([int(r["label"]) for r in rows])
            p = np.array([float(r["score"]) for r in rows])
            assert all(float(r["threshold"]) == m["threshold"] for r in rows)
            z = p >= m["threshold"]
            tn, fp, fn, tp = [int(n) for n in np.bincount(2 * y + z, minlength=4)]
            values = dict(
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
                auc=roc_auc_score(y, p),
                ap=average_precision_score(y, p),
                precision=tp / max(1, tp + fp),
                recall=tp / (tp + fn),
                f1=2 * tp / (2 * tp + fp + fn),
                fpr=fp / (fp + tn),
                fnr=fn / (tp + fn),
            )
            if group != "comparison":
                assert sum(r["status"] == "review" for r in rows) == m["review"]
                assert (
                    sum(r["status"] == "normal" and r["label"] == "1" for r in rows)
                    == m["released_fn"]
                )
            for metric, value in values.items():
                assert abs(value - m[metric]) < 1e-9, (group, k, metric)
            proof.append(
                dict(
                    group=group,
                    name=k,
                    n=len(rows),
                    threshold=m["threshold"],
                    **values,
                    check="PASS"
                )
            )
    return proof


if __name__ == "__main__":
    a = verify()
    with open("outputs/verification.csv", "w", newline="") as f:
        w = csv.DictWriter(f, a[0])
        w.writeheader()
        w.writerows(a)
    print("Verified", len(a))
