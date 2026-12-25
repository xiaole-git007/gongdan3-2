from .data import *


def build(only_eval=False):
    a = list(rows())
    with open("outputs/split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, a[0])
        w.writeheader()
        w.writerows(a)
    Path("cache").mkdir(exist_ok=True)
    for split in ["train", "valid", "test", "external"]:
        if only_eval and split in ("train", "valid"):
            continue
        rs = [r for r in a if r["split"] == split]
        x = []
        for r in rs:
            rate, v = wavfile.read(path(r["id"]))
            assert (
                rate == 16000
                and v.shape == (160000,)
                and hashlib.sha256(v.tobytes()).hexdigest() == r["sha"]
            )
            x.append(v)
        x = np.stack(x).astype("f") / 32768
        for level in [None] + (
            cfg["snr"] if split == "test" else [15, 5] if split == "train" else []
        ):
            key = split if level == None else split + str(level)
            z = (
                x
                if level == None
                else (
                    np.stack([scenario_noise(u, level) for u in x])
                    if split == "test"
                    else noise(x, level)
                )
            )
            np.save(
                "cache/q" + key,
                np.stack([np.sqrt(np.mean(z * z, 1)), np.mean(abs(z) >= 0.999, 1)], 1),
            )
            h = np.concatenate(
                [specs(z[i : i + 32]).cpu().numpy() for i in range(0, len(z), 32)]
            )
            print(key, h.shape, np.mean(abs(h[0] - mel(z[0])[:, :496])), flush=True)
            np.save("cache/" + key, h)


if __name__ == "__main__":
    build()
