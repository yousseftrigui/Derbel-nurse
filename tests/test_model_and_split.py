import os
from app import model
from ml.split_dataset import split
from app.synthetic import synthetic_foot


def test_model_absent_falls_back(monkeypatch):
    monkeypatch.setattr(model, "MODEL_PATH", "models/does_not_exist.pt")
    model._cache.clear()
    assert model.score("x.png") is None and model.assess(None, "x.png") is None


def test_split_is_stratified_and_disjoint(tmp_path):
    src = tmp_path / "raw"
    for cls in ("healthy", "ulcer"):
        (src / cls).mkdir(parents=True)
        for i in range(20):
            synthetic_foot(seed=i).save(src / cls / f"{i}.png")
    counts = split(str(src), str(tmp_path / "out"))
    assert counts["train/ulcer"] == 14 and counts["val/ulcer"] == 3 and counts["test/ulcer"] == 3
    names = [set(os.listdir(tmp_path / "out" / s / "ulcer")) for s in ("train", "val", "test")]
    assert not (names[0] & names[1]) and not (names[0] & names[2]) and not (names[1] & names[2])
