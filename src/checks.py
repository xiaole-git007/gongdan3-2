import unittest, io, csv, time, sys, json
from pathlib import Path


criteria = json.loads(Path("configs/criteria.json").read_text("utf8"))


class Log(unittest.TextTestResult):
    def startTest(self, test):
        self.start = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        name = test.id().split(".")[-1][5:]
        records.append(
            dict(
                case=name,
                criterion=criteria[name],
                source=test.id(),
                status=(
                    "FAIL"
                    if test in [t for t, _ in self.errors + self.failures]
                    else "PASS"
                ),
                ms=round((time.perf_counter() - self.start) * 1000, 2),
            )
        )
        super().stopTest(test)


if __name__ == "__main__":
    records = []
    s = io.StringIO()
    result = unittest.TextTestRunner(stream=s, verbosity=2, resultclass=Log).run(
        unittest.defaultTestLoader.discover("tests")
    )
    Path("outputs/test.txt").write_text(s.getvalue(), encoding="utf8")
    print(s.getvalue())
    with open("outputs/cases.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, records[0])
        w.writeheader()
        w.writerows(records)
    sys.exit(not result.wasSuccessful())
