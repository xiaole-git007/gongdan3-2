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
        for snr in [0, -5]:
            for uid in [good, bad]:
                v = client.get(f"/api/detect/{uid}?snr={snr}").json()["prediction"]
                self.assertEqual(v["status"], "review")
                self.assertIsNone(v["confidence"])
                self.assertTrue(v["low_confidence"] and v["manual_review"])
                self.assertIn("noise", v["review_reasons"])

    def test_A07_domain(self):
        a = client.get("/api/report").json()
        self.assertEqual(a["domain"]["target"]["n"], 600)
        self.assertEqual(len(a["domain"]), 8)

    def test_A08_empty(self):
        res = upload(b"")
        self.assertEqual((res.status_code, res.json()["detail"]), (422, "EMPTY_AUDIO"))

    def test_A09_corrupt(self):
        res = upload(b"junk")
        self.assertEqual(
            (res.status_code, res.json()["detail"]), (422, "INVALID_WAV_OR_LENGTH")
        )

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
            self.assertEqual(int(v["raw_status"] == "abnormal"), int(r["pred"]))
            self.assertEqual(v["status"], r["status"])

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
            for base in ["ae", "plain"]:
                self.assertGreaterEqual(a["fusion"][field], a[base][field])

    def test_unmarked_noise(self):
        for uid in [good, bad, "D04_03180", "D04_03067"]:
            for snr in [0, -5]:
                x = noise(read(path(uid).read_bytes())[0], snr, 1907)
                f = io.BytesIO()
                wavfile.write(
                    f, 16000, (x / max(1, abs(x).max()) * 32000).astype("int16")
                )
                d = upload(f.getvalue()).json()
                self.assertIsNone(d["synthetic_snr_db"])
                self.assertIn("noise", d["prediction"]["review_reasons"])
                self.assertEqual(d["prediction"]["status"], "review")

    def test_silence_short(self):
        p = upload(wav(8000, 8000)).json()["prediction"]
        self.assertTrue({"silent", "short"}.issubset(p["review_reasons"]))
        self.assertIsNone(p["confidence"])

    def test_multi(self):
        x = read(path(bad).read_bytes())[0]
        f = io.BytesIO()
        wavfile.write(f, 16000, np.r_[x, x * 0])
        d = upload(f.getvalue()).json()
        self.assertEqual(d["prediction"]["status"], "review")
        self.assertEqual(
            d["prediction"]["anomaly_score"], max(r["score"] for r in d["segments"])
        )

    def test_disagreement(self):
        d = client.get("/api/detect/D04_03067").json()["prediction"]
        self.assertEqual((d["raw_status"], d["status"]), ("normal", "review"))

    def test_confidence(self):
        v = client.get("/api/detect/" + bad).json()["prediction"]
        self.assertEqual(v["confidence_support"], 38)
        self.assertAlmostEqual(v["confidence"], 26 / 40)
        self.assertNotEqual(v["confidence"], v["anomaly_score"])

    def test_noise_batch_online(self):
        with open("outputs/predictions.csv", encoding="utf8") as f:
            for r in csv.DictReader(f):
                if r["sample"] != bad or r["scenario"] == "test":
                    continue
                d = client.get(
                    "/api/detect/" + bad + "?snr=" + r["scenario"][4:]
                ).json()["prediction"]
                self.assertAlmostEqual(
                    d["anomaly_score"], float(r["score"]), delta=0.001
                )
                self.assertEqual(d["status"], r["status"])

    def test_six_domains(self):
        with open("outputs/predictions.csv", encoding="utf8") as f:
            a = {
                r["group"]: r for r in csv.DictReader(f) if r["scenario"] == "external"
            }
        self.assertEqual(len(a), 6)
        for r in a.values():
            d = client.get("/api/detect/" + r["sample"]).json()["prediction"]
            self.assertAlmostEqual(d["anomaly_score"], float(r["score"]), delta=0.001)
            self.assertIn("domain", d["review_reasons"])

    def test_badcases(self):
        for err, n in [("FN", 62), ("FP", 5)]:
            d = client.get("/api/errors?kind=" + err).json()
            self.assertEqual(d["total"], n)
            for r in d["items"]:
                self.assertNotEqual(r["label"], r["pred"])
                self.assertTrue(r["action"])

    def test_evidence(self):
        from src.verify import verify

        self.assertEqual(len(verify()), 18)

    def test_external_upload(self):
        r = next(r for r in rows() if r["split"] == "external")
        d = upload(path(r["id"]).read_bytes()).json()
        self.assertEqual(d["dataset_id"], "D05")
        self.assertEqual(d["prediction"]["status"], "review")

    def test_audio_replay(self):
        for level in [20, 10, 0, -5]:
            d = client.get("/api/listen/" + bad + "?snr=" + str(level))
            self.assertEqual(d.status_code, 200)
            self.assertEqual(read(d.content)[1], 10)

    def test_full_guard(self):
        m = client.get("/api/report").json()["noise"]
        for key in ["test0", "test-5"]:
            self.assertEqual(m[key]["blind_review"], 1138)
            self.assertEqual(m[key]["accepted"], 0)
        self.assertLessEqual(m["test"]["released_fn"], 3)
        self.assertLessEqual(m["test"]["review"], 620)
        self.assertEqual(m["test"]["fn"],62)
