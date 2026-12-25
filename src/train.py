from .model import *


def train():
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    y = labels("train")
    v = labels("valid")
    a = tensor(get("train"))
    b = tensor(get("valid"))
    x = a[y == 0, None]
    mu = x.mean()
    sd = x.std()
    x = (x - mu) / sd
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    for e in range(8):
        for i in torch.randperm(len(x)).split(32):
            opt.zero_grad()
            loss = score(net, x[i]).mean()
            loss.backward()
            opt.step()
        print("AE", e, loss.item())
    with torch.no_grad():
        err = (
            torch.cat([score(net, (u[:, None] - mu) / sd) for u in b.split(64)])
            .cpu()
            .numpy()
        )
    torch.save(
        dict(
            state=net.state_dict(),
            mu=float(mu),
            sd=float(sd),
            threshold=float(np.quantile(err[v == 0], 0.95)),
        ),
        "models/ae.pt",
    )
    print("AE valid", quality(v, err))
    del x
    extra = [tensor(get("train" + str(n))) for n in [15, 5]]
    for mode in ["plain", "delta", "standard"]:
        net = cnn()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        best = -1
        for e in range(15):
            net.train()
            for i in torch.randperm(len(y)).split(48):
                x = (
                    a
                    if mode == "plain" or np.random.rand() < 0.55
                    else extra[np.random.randint(2)]
                )
                z = x[i]
                if mode != "plain" and np.random.rand() < 0.65:
                    z = mask(z)
                p = classify(net, z, mode)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    p, tensor(y[i.numpy()]), pos_weight=tensor(6.0)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                p = (
                    torch.cat([classify(net, u, mode) for u in b.split(64)])
                    .sigmoid()
                    .cpu()
                    .numpy()
                )
            q = quality(v, p)
            print(mode, e, round(q, 5), threshold(v, p))
            if q > best:
                best = q
                torch.save(
                    dict(
                        state=net.state_dict(),
                        threshold=threshold(v, p),
                        epoch=e + 1,
                        quality=q,
                        mode=mode,
                    ),
                    "models/" + mode + ".pt",
                )
    mode = max(
        ["standard", "delta"],
        key=lambda k: torch.load("models/" + k + ".pt", weights_only=True)["quality"],
    )
    Path("models/selected.txt").write_text(mode)


if __name__ == "__main__":
    train()
