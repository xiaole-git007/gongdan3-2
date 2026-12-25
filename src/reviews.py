"""Local review ledger. Machine analysis never counts as a human decision."""

import csv, io, sqlite3, hashlib
from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing
from typing import Literal
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from .policy import VERSION

router = APIRouter(tags=["归因与人工复核"])
DB = Path("local/reviews.sqlite3")
source = Path("outputs/attribution.csv")
batch = hashlib.sha256(source.read_bytes()).hexdigest()
with source.open(encoding="utf8") as f:
    cases = {r["case_id"]: r for r in csv.DictReader(f)}


def connect():
    DB.parent.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute(
        """CREATE TABLE IF NOT EXISTS reviews(
      id INTEGER PRIMARY KEY, batch TEXT, model TEXT, case_id TEXT, sha TEXT, reviewer TEXT,
      category TEXT,decision TEXT, note TEXT, created_utc TEXT, revision INTEGER,
      UNIQUE(batch,case_id,revision))"""
    )
    return db


class Entry(BaseModel):
    case_id: str
    batch: str
    reviewer: str = Field(min_length=1, max_length=60)
    category: Literal[
        "环境噪声",
        "标签存疑",
        "设备差异",
        "短时冲击",
        "负载变化",
        "弱异响",
        "其他",
        "暂不确定",
    ]
    decision: Literal["确认标注", "标注存疑", "需现场排查", "无法判断"]
    note: str = Field(min_length=3, max_length=1000)
    revision: int = Field(ge=0)
    listened: Literal[True]


def history(case_id=None):
    with closing(connect()) as db:
        q = "SELECT * FROM reviews WHERE batch=?"
        args = [batch]
        if case_id is not None:
            q += " AND case_id=?"
            args.append(case_id)
        return [dict(r) for r in db.execute(q + " ORDER BY id", args)]


@router.get("/api/reviews")
def get_history(case_id: str):
    if case_id not in cases:
        raise HTTPException(404, "UNKNOWN_CASE")
    return dict(batch=batch, case=cases[case_id], entries=history(case_id))


@router.post(
    "/api/reviews",
    status_code=201,
    description="仅供实际复听人员填写。按批次和样本场景追加，不覆盖历史记录。revision 为当前已有记录数。",
)
def add_review(item: Entry):
    if item.case_id not in cases:
        raise HTTPException(404, "UNKNOWN_CASE")
    if item.batch != batch:
        raise HTTPException(409, "BATCH_CHANGED")
    if not item.reviewer.strip() or len(item.note.strip()) < 3:
        raise HTTPException(422, "EMPTY_REVIEW")
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        n = db.execute(
            "SELECT COUNT(*) FROM reviews WHERE batch=? AND case_id=?",
            (batch, item.case_id),
        ).fetchone()[0]
        if item.revision != n:
            raise HTTPException(409, "RELOAD_REVIEW")
        db.execute(
            "INSERT INTO reviews VALUES(NULL,?,?,?,?,?,?,?,?,?,?)",
            (
                batch,
                VERSION,
                item.case_id,
                cases[item.case_id]["sha"],
                item.reviewer.strip(),
                item.category,
                item.decision,
                item.note.strip(),
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                n + 1,
            ),
        )
    return dict(saved=True, revision=n + 1)


@router.get("/api/errors")
def errors(
    scenario: str = "test",
    kind: str = "FN",
    group: str = "",
    page: int = 0,
    state: str = "all",
    priority: bool = False,
):
    latest = {r["case_id"]: r for r in history()}
    a = [
        dict(
            r,
            category=latest.get(r["case_id"], {}).get("category"),
            time=latest.get(r["case_id"], {}).get("created_utc"),
            reviewer=latest.get(r["case_id"], {}).get("reviewer"),
            human=latest[r["case_id"]]["decision"] if r["case_id"] in latest else "",
        )
        for r in cases.values()
        if r["scenario"] == scenario
        and r["error"] == kind
        and (not group or group == r["group"])
        and (not priority or r["priority"] == "0")
    ]
    total = len(a)
    if state != "all":
        a = [r for r in a if bool(r["human"]) == (state == "done")]
    i = max(0, page) * 8
    return dict(
        total=len(a),
        unfiltered=total,
        items=a[i : i + 8],
        completed=len(latest),
        cases=len(cases),
        urgent=sum(
            r["scenario"] == "test"
            and r["priority"] == "0"
            and r["case_id"] not in latest
            for r in cases.values()
        ),
    )


def safe(value):
    return (
        "'" + value
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
        else value
    )


@router.get("/api/reviews.csv")
def export_history():
    out = io.StringIO()
    records = history()
    index = {}
    for r in records:
        index.setdefault(r["case_id"], []).append(r)
    w = csv.writer(out)
    w.writerow(
        [
            "复核编号",
            "模型",
            "批次",
            "录音哈希",
            "错误类型",
            "自动分析",
            "数值依据",
            "原始标注",
            "原始预测",
            "系统处置",
            "人工复核状态",
            "复核人",
            "人工归因",
            "人工结论",
            "复听记录",
            "时间 UTC",
            "修订号",
        ]
    )
    for key, r in cases.items():
        for v in index.get(key, [{}]):
            w.writerow(
                [
                    key,
                    VERSION,
                    batch,
                    r["sha"],
                    r["error"],
                    r["cause"],
                    r["evidence"],
                    r["label"],
                    r["pred"],
                    r["status"],
                    "已有记录" if v else "待人工复核",
                ]
                + [
                    safe(v.get(k, ""))
                    for k in [
                        "reviewer",
                        "category",
                        "decision",
                        "note",
                        "created_utc",
                        "revision",
                    ]
                ]
            )
    return Response(
        out.getvalue().encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=reviews.csv"},
    )
