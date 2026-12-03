"""Rule-based daily suggestions from glucose + meals + activity (auditable, no LLM).

Every suggestion lists the variables that triggered it ('reason') and a knowledge-base
source ('kb'). Thresholds are ASSUMPTIONS until a clinician sets them per patient.
No dose, medicine or treatment advice is produced here.
"""
import re
from datetime import datetime, timedelta, timezone

from .rag import norm

TZ = timezone(timedelta(hours=1))   # Tunisia, no daylight saving
LOW, HIGH, URGENT_HIGH = 70.0, 180.0, 300.0   # mg/dL, assumptions
FLAGGED = {"change_detected_review_with_clinician", "appearance_flagged_review_with_clinician"}
RANK = {"urgent": 0, "plan": 0.5, "attention": 1, "info": 2, "good": 3}   # urgent safety first, then the doctor's plan

LEX = {  # qualitative food classes (no carbohydrate grams: unverified)
    "starch": ["couscous", "bread", "pain", "baguette", "khobz", "tabouna", "pasta", "pates", "makrouna",
               "spaghetti", "rice", "riz", "potato", "patate", "pomme de terre", "lablabi", "mlawi", "pizza"],
    "sweet": ["makroudh", "makroud", "makrout", "baklawa", "bambalouni", "zlebia", "cake", "gateau",
              "chocolate", "chocolat", "dessert", "sugar", "sucre", "honey", "miel", "loukoum", "ice cream",
              "glace", "biscuit", "dates", "date", "dattes", "datte"],
    "sugary_drink": ["soda", "coca", "fanta", "boga", "juice", "jus", "limonade", "sirop", "sweet tea", "the sucre"],
    "fried": ["brik", "fried", "frit", "frites", "fries", "kafteji", "fricasse", "beignet", "chips"],
    "vegetables": ["salad", "salade", "mechouia", "vegetable", "legume", "tomato", "tomate", "cucumber",
                   "concombre", "zucchini", "courgette", "carrot", "carotte", "pepper", "poivron", "broccoli", "spinach"],
    "protein": ["chicken", "poulet", "fish", "poisson", "tuna", "thon", "egg", "oeuf", "meat", "viande",
                "lamb", "agneau", "beef", "boeuf", "lentil", "lentille", "chickpea", "pois chiche", "ojja"],
}
KB_IDS = ["hypoglycemia#low-blood-sugar-basics", "hyperglycemia#high-blood-sugar-basics",
          "nutrition#doctor-plan-first", "nutrition#plate-method", "nutrition#drinks",
          "nutrition#tunisian-dishes", "activity#moving-more", "activity#exercise-and-low-sugar",
          "activity#activity-and-feet", "foot-care#see-a-clinician-quickly", "emotional-support#feeling-overwhelmed"]


def parse_ts(ts: str) -> datetime:
    d = datetime.fromisoformat(ts)
    return d if d.tzinfo else d.replace(tzinfo=TZ)


def classify(text: str) -> set:
    t = norm(text)
    return {c for c, kws in LEX.items() if any(re.search(r"\b" + re.escape(k) + r"s?\b", t) for k in kws)}


def _g(v): return f"{v / 100:.2f}"


def suggest(day: dict, low: float = LOW, high: float = HIGH) -> list[dict]:
    out = []

    def add(id, sev, title, text, reason, kb):
        out.append({"id": id, "severity": sev, "title": title, "text": text, "reason": reason, "kb": kb})

    gl, meals, acts = day.get("glucose", []), day.get("meals", []), day.get("activities", [])
    vals = [r["mgdl"] for r in gl]
    plan = (day.get("plan") or "").strip()
    foot_flag = day.get("foot_status") in FLAGGED
    minutes = sum(a["minutes"] for a in acts)
    cats = set().union(*[classify(m["description"]) for m in meals]) if meals else set()

    if plan:
        add("doctor_plan", "plan", "Your doctor's plan comes first", plan,
            "Plan entered for this patient. Tips below are general and never override it.", "nutrition#doctor-plan-first")
    lows = [v for v in vals if v < low]
    if lows:
        add("low_glucose", "urgent", "A low reading today",
            f"You had a reading of {_g(min(lows))} g/L, below {_g(low)}. Follow the low-sugar plan your care team gave you "
            "(commonly about 15 g of fast sugar, then recheck after 15 minutes). If you feel confused or cannot swallow safely, "
            "call emergency services. Tell your doctor about this low; don't change any dose yourself.",
            f"{len(lows)} reading(s) below {_g(low)} g/L today", "hypoglycemia#low-blood-sugar-basics")
    if any(v >= URGENT_HIGH for v in vals):
        add("very_high", "attention", "A very high reading today",
            f"One reading was {_g(max(vals))} g/L. Drink water, recheck, and contact your care team today, "
            "especially if you feel unwell (vomiting, stomach pain, fast breathing, confusion means urgent care).",
            f"max reading {_g(max(vals))} g/L >= {_g(URGENT_HIGH)} (assumed alert level)", "hyperglycemia#high-blood-sugar-basics")
    if foot_flag:
        add("foot_flag", "attention", "Your last foot check flagged a change",
            "Show your feet to your doctor or podiatrist soon. Until then, avoid long walks and never go barefoot.",
            "last foot photo status = review with clinician", "foot-care#see-a-clinician-quickly")

    shown = 0
    for r in gl:
        if r["meal_tag"] != "after_meal" or r["mgdl"] <= high or shown >= 2:
            continue
        rt = parse_ts(r["ts"])
        prev = [m for m in meals if timedelta(0) <= rt - parse_ts(m["ts"]) <= timedelta(hours=5)]
        m = max(prev, key=lambda x: parse_ts(x["ts"])) if prev else None
        mc = classify(m["description"]) if m else set()
        why = ("Starchy or sweet foods raise blood sugar the most. " if mc & {"starch", "sweet", "sugary_drink"}
               else "Portion size, stress, sleep or illness can all play a part. ")
        meal_txt = f" after {m['meal_type']} ({m['description']})" if m else " after a meal"
        add(f"post_meal_high_{shown}", "attention", "A high reading after eating",
            f"Your reading{meal_txt} was {_g(r['mgdl'])} g/L, above {_g(high)}. {why}Next time try a smaller portion of starch or sweets, "
            "fill half the plate with vegetables, add a protein, and drink water. If this keeps happening, tell your care team.",
            f"after_meal reading {_g(r['mgdl'])} g/L > {_g(high)}; meal classes: {sorted(mc) or 'unknown'}", "nutrition#plate-method")
        shown += 1

    if "sugary_drink" in cats:
        add("sugary_drink", "info", "A sugary drink today",
            "Sweetened drinks raise blood sugar fast. Water, unsweetened tea or an infusion are better choices.",
            "sugary drink found in today's meals", "nutrition#drinks")
    if "sweet" in cats:
        add("sweets", "info", "Sweets today",
            "Makroudh, baklawa, dates and similar treats are concentrated sugar. Keep them small and occasional, ideally within a meal.",
            "sweet food found in today's meals", "nutrition#tunisian-dishes")
    if sum(bool(classify(m["description"]) & {"fried"}) for m in meals) >= 2:
        add("fried", "info", "Fried food twice today",
            "Fried dishes (brik, fricasse, kafteji) add a lot of fat. Baked, grilled or steamed versions are a better choice.",
            "fried food in 2+ meals today", "nutrition#tunisian-dishes")
    for m in meals:
        c = classify(m["description"])
        if "starch" in c and not c & {"vegetables", "protein"}:
            add("plate_balance", "info", "Balance the plate",
                f"Your {m['meal_type']} ({m['description']}) looks starch-only. Add vegetables or salad and a protein to make it gentler on blood sugar.",
                "starch without vegetables or protein in a logged meal", "nutrition#plate-method")
            break

    if minutes == 0:
        if foot_flag:
            add("move_ask", "info", "Moving today", "Ask your doctor what movement is safe for your feet before walking more.",
                "no activity logged and foot check flagged", "activity#activity-and-feet")
        else:
            add("move", "info", "A little movement", "A gentle 10 to 15 minute walk after a meal is commonly suggested. "
                "Check with your care team that it suits you, and wear proper shoes.", "no activity logged today", "activity#moving-more")
    elif lows:
        add("exercise_low", "attention", "Activity and low sugar",
            "Activity can lower blood sugar, sometimes hours later. Keep fast-acting sugar with you and ask your care team how to prepare.",
            f"{minutes} min activity and a low reading today", "activity#exercise-and-low-sugar")
    elif minutes >= 30:
        add("active_good", "good", "Nice, you moved today", f"{minutes} minutes of activity logged. Keep it up, and check your feet afterwards.",
            f"{minutes} min activity", "activity#moving-more")

    if not meals:
        add("log_meals", "info", "Log what you eat", "Add your meals so I can link them to your readings and give better tips.",
            "no meals logged today", "nutrition#plate-method")
    if vals and all(low <= v <= high for v in vals) and len(vals) >= 2:
        add("in_range", "good", "Good day so far", f"All {len(vals)} readings today are inside your target range.",
            f"{len(vals)}/{len(vals)} readings in range", "nutrition#plate-method")
    return sorted(out, key=lambda s: RANK[s["severity"]])
