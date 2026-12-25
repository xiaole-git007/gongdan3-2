from .predict import *
from .features import visual
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from time import perf_counter
from typing import Optional
import logging, threading

app = FastAPI(title="泵声检测 · 工单 03-2", version="2.0")
det = Detector()
lock = threading.Lock()
index = {r["id"]: r for r in rows() if r["split"] in ("test", "external")}


@app.get("/api/samples")
def samples():
    ids = ["D04_03101", "D04_04028"]
    with open("outputs/predictions.csv") as f:
        a = list(csv.DictReader(f))
    for err in ["FP", "FN"]:
        ids.append(
            next(
                r["sample"] for r in a if r["scenario"] == "test" and r["error"] == err
            )
        )
    return [index[k] for k in ids]


def checked(uid):
    if uid not in index:
        raise HTTPException(404, "UNKNOWN_SAMPLE")
    return path(uid)


@app.get("/api/audio/{uid}")
def audio(uid: str):
    return FileResponse(checked(uid), media_type="audio/wav")


def inspect(b, uid, dataset, snr=None):
    start = perf_counter()
    try:
        x, duration, rate = read(b)
    except Exception as e:
        logging.warning("WAV rejected %s", type(e).__name__)
        raise HTTPException(422, "EMPTY_AUDIO" if not b else "INVALID_WAV_OR_LENGTH")
    if snr is not None:
        if snr not in cfg["snr"]:
            raise HTTPException(422, "INVALID_SNR")
        x = noise(x, snr)
    segments = []
    with lock:
        parts = list(chunks(x))
        scores = det(specs(np.stack(parts)))
        for i, s in enumerate(scores):
            segments.append(
                dict(
                    start=i * 10,
                    end=min(duration, (i + 1) * 10),
                    score=float(s),
                    status="abnormal" if s >= det.t else "normal",
                )
            )
        k = int(scores.argmax())
        p = float(scores[k])
        plot = visual(parts[k])
    conf = (p - det.t) / (1 - det.t) if p >= det.t else (det.t - p) / det.t
    return dict(
        sample_id=uid,
        dataset_id=dataset,
        task_type="audio_anomaly_detection",
        model_version="audio_v2.0",
        prediction=dict(
            status=segments[k]["status"],
            anomaly_score=p,
            confidence=conf,
            threshold=det.t,
        ),
        features=dict(
            sample_rate=16000, source_rate=rate, duration_seconds=duration, **plot
        ),
        segments=segments,
        display_segment=k,
        synthetic_snr_db=snr,
        inference_time_ms=round(1000 * (perf_counter() - start), 2),
    )


@app.post(
    "/api/detect",
    description="WAV ≤120 秒。异常分数为各段 sigmoid 最大值 p。置信度为距离阈值 t 的归一化间隔，异常侧 (p-t)/(1-t)，正常侧 (t-p)/t，非校准概率。",
)
def detect(file: UploadFile, snr: Optional[int] = None):
    b = file.file.read(32000001)
    if len(b) > 32000000:
        raise HTTPException(413, "FILE_TOO_LARGE")
    return inspect(b, Path(file.filename or "upload").stem, "UPLOAD", snr)


@app.get("/api/detect/{uid}")
def sample(uid: str, snr: Optional[int] = None):
    return inspect(checked(uid).read_bytes(), uid, uid[:3], snr)


@app.get("/api/report")
def report():
    return FileResponse("outputs/report.json")


@app.get("/api/export/{name}")
def export(name: str):
    if name not in ["badcases", "predictions", "split"]:
        raise HTTPException(404)
    return FileResponse("outputs/" + name + ".csv", filename=name + ".csv")


app.mount("/", StaticFiles(directory="web", html=True), name="web")
