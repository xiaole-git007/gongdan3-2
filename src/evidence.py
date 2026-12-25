"""Reproduce the operating point from validation only. No test threshold search."""

from .policy import (
    Fusion,
    P,
    bin_key,
    precision_recall_curve,
    labels,
    get,
    rows,
    root,
    np,
    Path,
    json,
    hashlib,
)
from .verify import read, verify
from .evaluate import save
from collections import Counter


def build():
    verify()
    m = Fusion()
    x = get("valid")
    a = m.a.batch(x)
    b = m.b.batch(x)
    p = 0.75 * a + 0.25 * b
    v = [r for r in rows() if r["split"] == "valid"]
    y = labels("valid")
    assert len(v) == 802 and {r["condition"] for r in v} == {"id_04"}
    pr, rc, ts = precision_recall_curve(y, p)
    f = 2 * pr * rc / (pr + rc + 1e-12)
    i = int(np.argmax(np.where(rc[:-1] >= P["min_validation_recall"], f[:-1], -1)))
    assert abs(m.t - float(ts[i])) < 1e-5
    save(
        "thresholds",
        [
            dict(
                threshold=float(t),
                precision=pr[j],
                recall=rc[j],
                f1=f[j],
                eligible=int(rc[j] >= P["min_validation_recall"]),
                selected=int(j == i),
            )
            for j, t in enumerate(ts)
        ],
    )
    save(
        "validation",
        [
            dict(
                sample=r["id"],
                device=r["condition"],
                label=r["y"],
                plain=float(u),
                standard=float(w),
                score=float(s),
                pred=int(s >= m.t),
                bin=bin_key(s, m.t),
            )
            for r, u, w, s in zip(v, a, b, p)
        ],
    )
    bins = []
    for key, g in sorted(m.meta["bins"].items()):
        mask = np.array([bin_key(s, m.t) == key for s in p])
        assert (
            mask.sum() == g["n"] and ((p[mask] >= m.t) == y[mask]).sum() == g["correct"]
        )
        bins.append(
            dict(
                bin=key,
                **g,
                confidence=(g["correct"] + 1) / (g["n"] + 2) if g["n"] >= 20 else "",
            )
        )
    save("confidence_bins", bins)
    records = read("predictions")
    idx = {r["id"]: r for r in rows()}
    due = json.loads((root / "D05.json").read_text("utf8"))
    assert len({r["sha"] for r in due}) == len(due)
    assert {r["case_id"] for r in due if r["split"] != "train"} == {
        r["sample"] for r in records if r["scenario"] == "external"
    }
    plan = []
    for h in sorted({r["condition"] for r in due}):
        group = [r for r in due if r["condition"] == h]
        test = [r for r in group if r["split"] != "train"]
        assert all(r["split"] == h.split("/")[1] + "_test" for r in test)
        counts = Counter(r["ground_truth"]["y"] for r in test)
        assert counts == {0: 100, 1: 100}
        plan.append(
            dict(
                group=h,
                excluded_train=len(group) - len(test),
                normal=counts[0],
                abnormal=counts[1],
                used_for_fit=0,
            )
        )
    save("domain_plan", plan)
    # Compare against same-label observations within the same group and scenario.
    peers = {}

    def groupkey(r):
        return r["scenario"], r["group"], r["label"]

    for r in records:
        peers.setdefault(groupkey(r), []).append(
            [float(r["log_mean"]), float(r["time_std"])]
        )
    med = {k: np.median(values, axis=0) for k, values in peers.items()}
    cards = []
    for r in records:
        s = float(r["score"])
        q = float(r["secondary"])
        level = r["scenario"]
        assert abs(float(r["threshold"]) - m.t) < 1e-9
        raw = int(s >= m.t)
        assert raw == int(r["pred"])
        g = m.meta["bins"][bin_key(s, m.t)]
        if r["status"] == "review" or g["n"] < 20:
            assert not r["confidence"]
        else:
            assert (
                abs(float(r["confidence"]) - (g["correct"] + 1) / (g["n"] + 2)) < 1e-9
            )
        if not r["error"]:
            continue
        energy, spread = med[groupkey(r)]
        base = float(r["clean_score"]) if r["clean_score"] else None
        if level == "external":
            cause = "跨域误报" if r["error"] == "FP" else "跨域漏报"
            fact = f"工况 {r['group']}，原始分数 {s:.4f}，域外统一转复核"
        elif level != "test":
            flip = int(base >= m.t) != raw
            cause = "加噪后翻转" if flip else "原音错误延续"
            fact = f"人工 {level[4:]} dB，原音 {base:.4f}，加噪后 {s:.4f}，变化 {s-base:+.4f}"
        elif r["error"] == "FN":
            cause = "分支分歧拦截" if q >= m.b.t else "两分支均未报警"
            fact = f"标准化分支 {q:.4f}，分支阈值 {m.b.t:.4f}，融合分数 {s:.4f}"
        else:
            cause = (
                "标准化分支抬高分数"
                if (s - 0.25 * q) / 0.75 < m.t and q > s
                else "融合分数超阈值"
            )
            fact = f"普通分支约 {(s-.25*q)/.75:.4f}，标准化分支 {q:.4f}，超阈值 {s-m.t:.4f}"
        priority = (
            0
            if r["error"] == "FN" and r["status"] == "normal"
            else 1 if level == "test" else 2
        )
        cards.append(
            dict(
                **r,
                case_id=level + "/" + r["sample"],
                sha=idx[r["sample"]]["sha"],
                priority=priority,
                cause=cause,
                evidence=fact,
                energy_delta=round(float(r["log_mean"]) - energy, 5),
                spread_delta=round(float(r["time_std"]) - spread, 5),
                peer_n=len(peers[groupkey(r)]),
            )
        )
    cards.sort(key=lambda r: (r["priority"], r["scenario"], r["sample"]))
    save("attribution", cards)
    print(len(ts), len(cards), Counter(r["cause"] for r in cards))
    print(plan)


if __name__ == "__main__":
    build()
