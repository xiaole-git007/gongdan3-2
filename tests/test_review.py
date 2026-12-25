import csv, io, unittest, tempfile, re
from unittest.mock import patch
from pathlib import Path
from fastapi.testclient import TestClient
from src.api import app, det
from src import reviews
from src.verify import read

client = TestClient(app)


class Evidence(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = patch.object(reviews, "DB", Path(d.name) / "isolated.db")
        p.start()
        self.addCleanup(p.stop)
        self.payload = dict(
            case_id="test/D04_03068",
            batch=reviews.batch,
            reviewer="TEST_FIXTURE",
            decision="无法判断",
            category="其他",
            note="隔离测试记录",
            revision=0,
            listened=True,
        )

    def test_ledger(self):
        data = self.payload
        self.assertEqual(client.post("/api/reviews", json=data).status_code, 201)
        self.assertEqual(client.post("/api/reviews", json=data).status_code, 409)
        data.update(revision=1, note="隔离测试修订")
        self.assertEqual(client.post("/api/reviews", json=data).status_code, 201)
        v = client.get("/api/reviews", params={"case_id": data["case_id"]}).json()
        self.assertEqual(len(v["entries"]), 2)
        self.assertEqual(client.get("/api/errors?state=done").json()["total"], 1)
        lines = list(
            csv.reader(
                io.StringIO(client.get("/api/reviews.csv").content.decode("utf-8-sig"))
            )
        )
        self.assertEqual(len(lines), len(reviews.cases) + 2)
        self.assertEqual([row[-3] for row in lines if row[0]==data["case_id"] and row[-1]=="2"],[data["note"]])

    def test_unheard(self):
        for values, code in [
            ({"listened": False}, 422),
            ({"reviewer": "  "}, 422),
            ({"case_id": "none"}, 404),
            ({"batch": "none"}, 409),
        ]:
            self.assertEqual(
                client.post(
                    "/api/reviews", json={**self.payload, **values}
                ).status_code,
                code,
            )
        self.assertEqual(reviews.history(), [])

    def test_rejection(self):
        for name, flag in [("D04_03180", True), ("D04_04028", False)]:
            p = client.get("/api/detect/" + name).json()["prediction"]
            self.assertEqual(
                (p["low_confidence"], p["manual_review"], p["status"] == "review"),
                (flag, flag, flag),
            )

    def test_formula(self):
        p = client.get("/api/detect/D04_03101").json()["prediction"]
        self.assertLess(
            abs(p["anomaly_score"] - 0.75 * p["plain"] - 0.25 * p["secondary"]), 1e-6
        )
        self.assertEqual(det.decision(det.t, 0)["raw_status"], "abnormal")

    def test_threshold_audit(self):
        a = read("thresholds")
        self.assertEqual(len(a), 802)
        (chosen,) = [r for r in a if r["selected"] == "1"]
        self.assertAlmostEqual(float(chosen["threshold"]), det.t)
        self.assertGreaterEqual(float(chosen["recall"]), 0.6)
        self.assertEqual(
            float(chosen["f1"]),
            max(float(r["f1"]) for r in a if float(r["recall"]) >= 0.6),
        )

    def test_mapping(self):
        a = [r for r in read("split") if r["split"] == "external"]
        self.assertEqual(len(a), 1200)
        for r in a:
            domain, section, label = re.fullmatch(
                r"pump/(source|target)_test/section_(\d\d)_\1_test_(anomaly|normal)_\d+.wav",
                r["source"],
            ).groups()
            self.assertEqual(
                (section + "/" + domain, int(label == "anomaly")),
                (r["condition"], int(r["y"])),
            )
        self.assertEqual(
            sum(int(r["excluded_train"]) for r in read("domain_plan")), 3009
        )

    def test_audit_files(self):
        self.assertEqual(client.get("/api/errors").json()["urgent"], 3)
        a = read("badcases")
        self.assertEqual(len(a), len(reviews.cases))
        for r in a:
            card = reviews.cases[r["scenario"] + "/" + r["sample"]]
            self.assertTrue(card["cause"] and card["evidence"])
            self.assertEqual(card["score"], r["score"])
        self.assertEqual(client.get("/api/errors?priority=true").json()["total"], 3)

    def test_guide(self):
        x = client.get("/api/guide").json()
        for word in [
            "EMPTY_AUDIO",
            "INVALID_WAV_OR_LENGTH",
            "confidence",
            "0.75",
            "manual_review",
        ]:
            self.assertIn(word, x["api"])
        self.assertIn("id_04", x["design"])
        self.assertIn("anomaly_score", x["example"])
        self.assertEqual(client.get("/docs").status_code, 200)
