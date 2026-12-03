from datetime import datetime, timedelta
from app import diet, nurse, rag, safety

NOW = datetime.now(diet.TZ)
iso = lambda mins=0: (NOW - timedelta(minutes=mins)).isoformat()


def day(**kw):
    base = {"date": "x", "glucose": [], "meals": [], "activities": [], "foot_status": None, "plan": ""}
    return base | kw


def ids(d, **kw):
    return [s["id"] for s in diet.suggest(d, **kw)]


def test_every_kb_reference_exists():
    for k in diet.KB_IDS:
        assert rag.get(k), k


def test_retrieval_english_and_french():
    assert rag.search("shaky and sweating low sugar", 1)[0]["doc"] == "hypoglycemia"
    assert rag.search("hypoglycémie tremblement", 1)[0]["doc"] == "hypoglycemia"
    assert rag.search("ramadan jeune", 1)[0]["doc"] == "ramadan"


def test_post_meal_high_links_meal_and_reason():
    d = day(glucose=[{"ts": iso(0), "mgdl": 240, "meal_tag": "after_meal"}],
            meals=[{"ts": iso(90), "meal_type": "lunch", "description": "couscous and makroudh"}])
    s = {x["id"]: x for x in diet.suggest(d)}
    assert "post_meal_high_0" in s and "couscous" in s["post_meal_high_0"]["text"]
    assert "sweet" in s["post_meal_high_0"]["reason"] and s["post_meal_high_0"]["kb"]
    assert "sweets" in s and "plate_balance" in s


def test_low_is_first_and_safe():
    d = day(glucose=[{"ts": iso(), "mgdl": 55, "meal_tag": "fasting"}],
            activities=[{"ts": iso(), "kind": "walk", "minutes": 40, "intensity": "moderate"}])
    out = diet.suggest(d)
    assert out[0]["id"] == "low_glucose" and out[0]["severity"] == "urgent"
    assert "exercise_low" in [s["id"] for s in out]
    assert safety.filter_reply(" ".join(s["text"] for s in out))[1] is False


def test_foot_flag_changes_movement_advice():
    d = day(foot_status="change_detected_review_with_clinician")
    assert "move_ask" in ids(d) and "move" not in ids(d) and "foot_flag" in ids(d)


def test_plan_first_and_empty_day():
    assert ids(day(plan="Low salt, 3 meals"))[0] == "doctor_plan"
    assert "log_meals" in ids(day())


def test_safety_filters_and_detectors():
    assert safety.filter_reply("Take 10 units of insulin now")[1]
    assert safety.filter_reply("You should stop taking your medication")[1]
    assert safety.filter_reply("Arrête ton traitement")[1]
    assert not safety.filter_reply("A short walk after dinner is a nice idea.")[1]
    assert safety.is_crisis("I want to die") and safety.is_red_flag("he passed out")
    assert not safety.is_crisis("my sugar is high")


def test_nurse_crisis_and_offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = nurse.chat("I want to die", [], day(), {})
    assert r["mode"] == "safety" and "190" in r["reply"]
    r = nurse.chat("I feel tired and scared", [], day(glucose=[{"ts": iso(), "mgdl": 130, "meal_tag": "fasting"}]), {})
    assert r["mode"] == "offline" and "1.30" in r["reply"] and r["sources"]
    assert "Je suis" in nurse.chat("je suis fatigué", [], day(), {})["reply"]


def test_nurse_ai_path_and_filter(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(nurse, "_call_llm", lambda *a: "That sounds tiring. A short walk may help.")
    assert nurse.chat("hello", [], day(), {})["mode"] == "ai"
    monkeypatch.setattr(nurse, "_call_llm", lambda *a: "Increase your insulin dose tonight.")
    r = nurse.chat("hello", [], day(), {})
    assert r["mode"] == "filtered" and "insulin" not in r["reply"].lower().replace("starting or stopping", "")
    def boom(*a): raise RuntimeError("network")
    monkeypatch.setattr(nurse, "_call_llm", boom)
    assert nurse.chat("hello", [], day(), {})["mode"] == "offline"
