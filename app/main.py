"""FastAPI backend: glucose log + foot photo change detection + clinician report.

Run: uvicorn app.main:app --reload
"""
import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import diet, foot_change, glucose, model, nurse

DB_PATH = os.environ.get("DB_PATH", "data/app.db")
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "data/uploads")
os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="Diabetic foot & glucose tracker (decision support, not diagnosis)")


def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.executescript("""
    CREATE TABLE IF NOT EXISTS glucose(
      id INTEGER PRIMARY KEY, patient_id TEXT, ts TEXT, mgdl REAL, meal_tag TEXT);
    CREATE TABLE IF NOT EXISTS photos(
      id INTEGER PRIMARY KEY, patient_id TEXT, ts TEXT, side TEXT, path TEXT, result TEXT);
    CREATE TABLE IF NOT EXISTS meals(
      id INTEGER PRIMARY KEY, patient_id TEXT, ts TEXT, meal_type TEXT, description TEXT);
    CREATE TABLE IF NOT EXISTS activities(
      id INTEGER PRIMARY KEY, patient_id TEXT, ts TEXT, kind TEXT, minutes INTEGER, intensity TEXT);
    CREATE TABLE IF NOT EXISTS plans(patient_id TEXT PRIMARY KEY, text TEXT, updated TEXT);
    """)
    return c


class GlucoseIn(BaseModel):
    patient_id: str
    value: float
    unit: str = "mg/dL"
    meal_tag: str = "other"
    ts: datetime | None = None


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))


@app.get("/glucose/{patient_id}")
def glucose_list(patient_id: str, days: int = 14):
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT ts,mgdl,meal_tag FROM glucose WHERE patient_id=? AND ts>=? ORDER BY ts",
            (patient_id, since))]


@app.post("/glucose")
def add_glucose(g: GlucoseIn):
    try:
        mgdl = glucose.validate_reading(g.value, g.unit, g.meal_tag)
    except ValueError as e:
        raise HTTPException(422, str(e))
    ts = (g.ts or datetime.now(timezone.utc)).isoformat()
    with conn() as c:
        c.execute("INSERT INTO glucose(patient_id,ts,mgdl,meal_tag) VALUES(?,?,?,?)",
                  (g.patient_id, ts, mgdl, g.meal_tag))
    return {"stored_mgdl": mgdl, "ts": ts}


@app.get("/glucose/{patient_id}/summary")
def glucose_summary(patient_id: str, days: int = 14,
                    low: float = glucose.DEFAULT_RANGE_MGDL[0],
                    high: float = glucose.DEFAULT_RANGE_MGDL[1]):
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with conn() as c:
        rows = [dict(r) for r in c.execute(
            "SELECT ts,mgdl,meal_tag FROM glucose WHERE patient_id=? AND ts>=? ORDER BY ts",
            (patient_id, since))]
    return glucose.summarize(rows, low, high)


@app.post("/foot/{patient_id}/{side}")
async def add_photo(patient_id: str, side: str, file: UploadFile = File(...)):
    if side not in {"left_sole", "right_sole", "left_top", "right_top"}:
        raise HTTPException(422, "side must be left_sole, right_sole, left_top or right_top")
    path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.png")
    with open(path, "wb") as f:
        f.write(await file.read())
    try:
        cur = foot_change.load(path)
    except Exception:
        os.remove(path)
        raise HTTPException(422, "could not read image")
    with conn() as c:
        prev = c.execute("SELECT path FROM photos WHERE patient_id=? AND side=? "
                         "ORDER BY id DESC LIMIT 1", (patient_id, side)).fetchone()
        if prev is None:
            q = foot_change.quality_check(cur)
            result = {"status": "baseline_saved" if q["ok"] else "retake_photo", "quality": q,
                      "disclaimer": foot_change.DISCLAIMER}
        else:
            result = foot_change.compare(foot_change.load(prev["path"]), cur)
        if result["status"] != "retake_photo":
            ml = model.assess(prev["path"] if prev else None, path)
            if ml:                       # ML score is added evidence; either signal triggers review
                result["model"] = ml
                if ml["flag_review"] and result["status"] in {"baseline_saved", "no_notable_change"}:
                    result["status"] = "appearance_flagged_review_with_clinician"
            c.execute("INSERT INTO photos(patient_id,ts,side,path,result) VALUES(?,?,?,?,?)",
                      (patient_id, datetime.now(timezone.utc).isoformat(), side, path,
                       json.dumps(result)))
        else:
            os.remove(path)
    return result


@app.get("/report/{patient_id}")
def report(patient_id: str, days: int = 14):
    """Summary a patient can show their clinician. Data in, human review out."""
    with conn() as c:
        photos = [dict(r) for r in c.execute(
            "SELECT ts,side,result FROM photos WHERE patient_id=? ORDER BY id DESC LIMIT 20",
            (patient_id,))]
    for p in photos:
        p["result"] = json.loads(p["result"])
    return {
        "patient_id": patient_id,
        "glucose": glucose_summary(patient_id, days),
        "foot_checks": photos,
        "disclaimer": foot_change.DISCLAIMER,
    }


# ---------- meals, activity, doctor plan, daily suggestions, Derbel Nurse ----------
MEAL_TYPES = {"breakfast", "lunch", "dinner", "snack", "other"}
INTENSITIES = {"light", "moderate", "vigorous"}


class MealIn(BaseModel):
    patient_id: str
    description: str
    meal_type: str = "other"
    ts: datetime | None = None


class ActivityIn(BaseModel):
    patient_id: str
    kind: str
    minutes: int
    intensity: str = "moderate"
    ts: datetime | None = None


class PlanIn(BaseModel):
    text: str


class ChatIn(BaseModel):
    patient_id: str
    message: str
    history: list[dict] = []


@app.post("/meals")
def add_meal(m: MealIn):
    if not m.description.strip() or m.meal_type not in MEAL_TYPES:
        raise HTTPException(422, f"description required; meal_type must be one of {sorted(MEAL_TYPES)}")
    ts = (m.ts or datetime.now(timezone.utc)).isoformat()
    with conn() as c:
        c.execute("INSERT INTO meals(patient_id,ts,meal_type,description) VALUES(?,?,?,?)",
                  (m.patient_id, ts, m.meal_type, m.description.strip()[:200]))
    return {"ok": True}


@app.post("/activities")
def add_activity(a: ActivityIn):
    if not a.kind.strip() or not 1 <= a.minutes <= 600 or a.intensity not in INTENSITIES:
        raise HTTPException(422, "kind required; minutes 1-600; intensity light, moderate or vigorous")
    ts = (a.ts or datetime.now(timezone.utc)).isoformat()
    with conn() as c:
        c.execute("INSERT INTO activities(patient_id,ts,kind,minutes,intensity) VALUES(?,?,?,?,?)",
                  (a.patient_id, ts, a.kind.strip()[:80], a.minutes, a.intensity))
    return {"ok": True}


@app.put("/plan/{patient_id}")
def set_plan(patient_id: str, p: PlanIn):
    with conn() as c:
        c.execute("INSERT INTO plans(patient_id,text,updated) VALUES(?,?,?) ON CONFLICT(patient_id) "
                  "DO UPDATE SET text=excluded.text, updated=excluded.updated",
                  (patient_id, p.text.strip()[:1000], datetime.now(timezone.utc).isoformat()))
    return {"ok": True}


def day_data(patient_id: str) -> dict:
    today = datetime.now(diet.TZ).date()
    with conn() as c:
        q = lambda sql: [dict(r) for r in c.execute(sql, (patient_id,))]
        g = q("SELECT ts,mgdl,meal_tag FROM glucose WHERE patient_id=? ORDER BY ts DESC LIMIT 200")
        m = q("SELECT ts,meal_type,description FROM meals WHERE patient_id=? ORDER BY ts DESC LIMIT 100")
        a = q("SELECT ts,kind,minutes,intensity FROM activities WHERE patient_id=? ORDER BY ts DESC LIMIT 100")
        foot = c.execute("SELECT result FROM photos WHERE patient_id=? ORDER BY id DESC LIMIT 1", (patient_id,)).fetchone()
        plan = c.execute("SELECT text FROM plans WHERE patient_id=?", (patient_id,)).fetchone()
    keep = lambda rows: [r for r in rows if diet.parse_ts(r["ts"]).astimezone(diet.TZ).date() == today][::-1]
    return {"date": today.isoformat(), "glucose": keep(g), "meals": keep(m), "activities": keep(a),
            "foot_status": json.loads(foot["result"])["status"] if foot else None,
            "plan": plan["text"] if plan else ""}


@app.get("/suggestions/{patient_id}")
def suggestions(patient_id: str):
    day = day_data(patient_id)
    return {"day": day, "suggestions": diet.suggest(day),
            "disclaimer": "General suggestions only. They never replace your doctor's plan and never change treatment."}


@app.post("/nurse/chat")
def nurse_chat(c: ChatIn):
    if not c.message.strip():
        raise HTTPException(422, "message required")
    return nurse.chat(c.message, c.history, day_data(c.patient_id), glucose_summary(c.patient_id))
