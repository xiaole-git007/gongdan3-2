import unittest
from fastapi.testclient import TestClient
from src.api import app, det
from src.data import *

client = TestClient(app)
good = "D04_04028"
bad = "D04_03101"


def upload(b):
    return client.post("/api/detect", files={"file": ("demo.wav", b, "audio/wav")})


def wav(n, rate):
    b = io.BytesIO()
    wavfile.write(b, rate, np.zeros((n, 2), dtype=np.int16))
    return b.getvalue()


class Checks(unittest.TestCase):
    def test_A01_normal(self):
        self.assertEqual(
            upload(path(good).read_bytes()).json()["prediction"]["status"], "normal"
        )

    def test_A02_abnormal(self):
        self.assertEqual(
            upload(path(bad).read_bytes()).json()["prediction"]["status"], "abnormal"
        )

    def test_A03_duration(self):
        r = upload(wav(165000, 16000)).json()
        self.assertEqual(len(r["segments"]), 2)
        self.assertEqual(len(r["features"]["mel"]), 64)

    def test_A04_resample(self):
        x, d, s = read(wav(8000, 8000))
        self.assertEqual(x.shape, (16000,))

    def test_A05_noise(self):
        x = np.ones(100000, dtype="f")
        self.assertAlmostEqual(
            -10 * np.log10(np.mean((noise(x, 20) - x) ** 2)), 20, places=3
        )
        self.assertEqual(
            client.get("/api/detect/" + bad + "?snr=20").json()["synthetic_snr_db"], 20
        )

    def test_A06_strong(self):
        self.assertIn(
            "confidence",
            client.get("/api/detect/" + bad + "?snr=-5").json()["prediction"],
        )

    def test_A07_domain(self):
        a = client.get("/api/report").json()
        self.assertEqual(a["domain"]["target"]["n"], 600)
        self.assertEqual(len(a["domain"]), 8)

    def test_A08_empty(self):
        self.assertEqual(upload(b"").json()["detail"], "EMPTY_AUDIO")

    def test_A09_corrupt(self):
        self.assertEqual(upload(b"junk").status_code, 422)

    def test_A10_repeat(self):
        self.assertEqual(
            *[client.get("/api/detect/" + good).json()["prediction"] for _ in range(2)]
        )

    def test_split(self):
        a = list(rows())
        self.assertEqual(len(set(r["sha"] for r in a)), 5405)
        self.assertEqual(
            {r["condition"] for r in a if r["split"] == "train"}, {"id_00", "id_02"}
        )

    def test_golden(self):
        for r in json.loads(Path("tests/golden/cases.json").read_text()):
            v = client.get("/api/detect/" + r["sample"]).json()["prediction"]
            self.assertAlmostEqual(v["anomaly_score"], float(r["score"]), delta=0.001)
            self.assertEqual(int(v["status"] == "abnormal"), int(r["pred"]))

    def test_unknown(self):
        self.assertEqual(client.get("/api/detect/invalid").status_code, 404)

    def test_mel(self):
        a = read(path(bad).read_bytes())[0]
        self.assertLess(
            abs(specs(a[None]).cpu().numpy()[0] - mel(a)[:, :496]).mean(), 0.0001
        )

    def test_metrics(self):
        a = client.get("/api/report").json()["comparison"]
        for field in ["auc", "ap", "recall", "f1"]:
            self.assertGreaterEqual(a["standard"][field], a["ae"][field])
