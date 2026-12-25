from .model import *


class Detector:
    def __init__(self, name=None):
        self.name = name or Path("models/selected.txt").read_text().strip()
        self.ck = torch.load(
            "models/" + self.name + ".pt", map_location=device, weights_only=True
        )
        self.net = network() if self.name == "ae" else cnn()
        self.net.load_state_dict(self.ck["state"])
        self.net.eval()
        self.t = self.ck["threshold"]

    @torch.inference_mode()
    def __call__(self, x):
        x = tensor(x)
        if self.name == "ae":
            p = score(self.net, (x[:, None] - self.ck["mu"]) / self.ck["sd"])
        else:
            p = classify(self.net, x, self.name).sigmoid()
        return p.cpu().numpy()

    def batch(self, x):
        return np.concatenate([self(x[i : i + 64]) for i in range(0, len(x), 64)])
