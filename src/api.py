from .policy import *
from .features import visual
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from time import perf_counter
from typing import Optional
import logging, threading

app = FastAPI(title="泵声检测 · 工单 03-2", version=VERSION)
det = Fusion()
lock = threading.Lock()
external_hashes = {r["sha"] for r in rows() if r["split"] == "external"}
index = {r["id"]: r for r in rows() if r["split"] in ("test", "external")}


@app.get("/api/samples")
def samples():
    ids = ["D04_03101", "D04_04028"]
    with open("outputs/predictions.csv", encoding="utf8") as f:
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
    if dataset == "UPLOAD" and len(x) == 160000:
        pcm = np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2")
        if hashlib.sha256(pcm.tobytes()).hexdigest() in external_hashes:
            dataset = "D05"
    if snr is not None:
        if snr not in cfg["snr"]:
            raise HTTPException(422, "INVALID_SNR")
        x = scenario_noise(x, snr)
    segments = []
    with lock:
        parts = list(chunks(x))
        z = specs(np.stack(parts)).cpu().numpy()
        scores = det(z)
        secondary = det.b(z)
        for i, (score, second, floor) in enumerate(
            zip(scores, secondary, floor_ratio(z))
        ):
            u = x[i * 160000 : (i + 1) * 160000]
            end = min(duration, 10 * (i + 1))
            d = det.decision(
                score,
                floor,
                end - i * 10,
                np.sqrt(np.mean(u * u)),
                np.mean(abs(u) >= 0.999),
                snr,
                second,
                dataset == "D05",
            )
            segments.append(
                dict(
                    start=i * 10,
                    end=end,
                    score=float(score),
                    secondary=float(second),
                    **d
                )
            )
        k = int(scores.argmax())
        plot = visual(parts[k])
    pred = {
        key: v for key, v in segments[k].items() if key not in ["start", "end", "score"]
    }
    reasons = sorted(
        set(reason for seg in segments for reason in seg["review_reasons"])
    )
    if reasons:
        pred.update(status="review", confidence=None, review_reasons=reasons)
    if len(segments) > 1:
        pred.update(confidence=None)
    return dict(
        sample_id=uid,
        dataset_id=dataset,
        task_type="audio_anomaly_detection",
        model_version=VERSION,
        prediction=pred,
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
    description="WAV ≤120 秒。anomaly_score 为每段双 CNN 加权分数的最大值。confidence 为 D04 验证集同判定同分箱的平滑正确率 (正确数+1)/(样本数+2)，复核、多段或不足20条时为空。raw_status 为原始判定，status=review 禁止直接判正常。",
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
    if name not in [
        "badcases",
        "predictions",
        "split",
        "baselines",
        "cases",
        "verification",
    ]:
        raise HTTPException(404)
    return FileResponse("outputs/" + name + ".csv", filename=name + ".csv")


@app.get("/api/errors")
def errors(scenario: str = "test", kind: str = "FN", group: str = "", page: int = 0):
    with open("outputs/badcases.csv", encoding="utf8") as f:
        a = [
            r
            for r in csv.DictReader(f)
            if r["scenario"] == scenario
            and r["error"] == kind
            and (not group or group == r["group"])
        ]
    i = max(0, page) * 8
    return dict(total=len(a), items=a[i : i + 8])


@app.get("/api/checks")
def checks():
    with open("outputs/cases.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@app.get("/api/listen/{uid}")
def listen(uid: str, snr: int):
    if snr not in cfg["snr"]:
        raise HTTPException(422)
    x, _, _ = read(checked(uid).read_bytes())
    x = scenario_noise(x, snr)
    buf = io.BytesIO()
    wavfile.write(buf, 16000, (x / max(1, abs(x).max()) * 32767).astype("int16"))
    from fastapi.responses import Response

    return Response(buf.getvalue(), media_type="audio/wav")


app.mount("/", StaticFiles(directory="web", html=True), name="web")
