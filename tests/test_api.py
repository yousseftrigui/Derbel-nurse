import io
import os
import tempfile

tmp = tempfile.mkdtemp()
os.environ["DB_PATH"] = os.path.join(tmp, "t.db")
os.environ["UPLOAD_DIR"] = os.path.join(tmp, "up")

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402
from app.synthetic import synthetic_foot  # noqa: E402

client = TestClient(app)


def png(**kw):
    b = io.BytesIO()
    synthetic_foot(**kw).save(b, format="PNG")
    return b.getvalue()


def test_glucose_flow():
    assert client.post("/glucose", json={"patient_id": "demo", "value": 1.1,
                                          "unit": "g/L", "meal_tag": "fasting"}).status_code == 200
    assert client.post("/glucose", json={"patient_id": "demo", "value": 9999}).status_code == 422
    assert client.get("/glucose/demo/summary").json()["count"] == 1


def test_photo_flow():
    f = lambda **kw: {"file": ("f.png", png(**kw), "image/png")}
    assert client.post("/foot/demo/left_sole", files=f(seed=1)).json()["status"] == "baseline_saved"
    r = client.post("/foot/demo/left_sole", files=f(seed=3, red_patch=True)).json()
    assert r["status"] == "change_detected_review_with_clinician"
    assert client.get("/report/demo").json()["foot_checks"]


def test_home_and_glucose_list():
    assert "FootSense" in client.get("/").text
    client.post("/glucose", json={"patient_id": "ui", "value": 100, "meal_tag": "bedtime"})
    assert client.get("/glucose/ui").json()[0]["mgdl"] == 100


def test_meals_activity_plan_suggestions_chat(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    c = client
    c.post("/glucose", json={"patient_id": "d1", "value": 2.4, "unit": "g/L", "meal_tag": "after_meal"})
    assert c.post("/meals", json={"patient_id": "d1", "description": "couscous", "meal_type": "lunch"}).status_code == 200
    assert c.post("/meals", json={"patient_id": "d1", "description": "", "meal_type": "lunch"}).status_code == 422
    assert c.post("/activities", json={"patient_id": "d1", "kind": "walk", "minutes": 20}).status_code == 200
    assert c.post("/activities", json={"patient_id": "d1", "kind": "walk", "minutes": 0}).status_code == 422
    assert c.put("/plan/d1", json={"text": "Low salt"}).status_code == 200
    s = c.get("/suggestions/d1").json()
    assert s["suggestions"][0]["id"] == "doctor_plan" and s["day"]["meals"]
    r = c.post("/nurse/chat", json={"patient_id": "d1", "message": "I am worried about my sugar"}).json()
    assert r["reply"] and r["mode"] == "offline"
