"""Optional ML scorer. If torch or the checkpoint is missing, returns None and the app
falls back to the heuristic. Output is 'lesion-like appearance', NOT a diagnosis."""
import os

MODEL_PATH = os.environ.get("MODEL_PATH", "models/foot_cls.pt")
DELTA_FLAG = 0.15   # ASSUMPTION: rise in score between photos worth showing a clinician; tune on val
_cache: dict = {}


def _load():
    if "m" in _cache:
        return _cache["m"]
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(MODEL_PATH)
        from ml.common import load_checkpoint   # imports torch
        _cache["m"] = load_checkpoint(MODEL_PATH)
    except Exception:
        _cache["m"] = None
    return _cache["m"]


def score(image_path: str):
    loaded = _load()
    if loaded is None:
        return None
    import torch
    from PIL import Image
    from ml.common import eval_transform
    model, ck = loaded
    x = eval_transform(ck["size"])(Image.open(image_path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        p = float(torch.sigmoid(model(x)).item())
    return {"p_lesion_like": round(p, 3), "threshold": round(ck["threshold"], 3)}


def assess(prev_path, cur_path):
    cur = score(cur_path)
    if cur is None:
        return None
    prev = score(prev_path) if prev_path else None
    delta = round(cur["p_lesion_like"] - prev["p_lesion_like"], 3) if prev else None
    flag = cur["p_lesion_like"] >= cur["threshold"] or (delta is not None and delta >= DELTA_FLAG)
    return {**cur, "p_prev": prev["p_lesion_like"] if prev else None, "delta": delta,
            "flag_review": bool(flag), "delta_flag_threshold": DELTA_FLAG}
