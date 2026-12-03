# ML pipeline: ulcer-like appearance score

Task: binary image classifier (healthy vs ulcer) used to **flag appearance changes for clinician
review**. It is not a diagnostic tool.

## 1. Get data (you must do this; it cannot be bundled)
Use a public diabetic foot ulcer dataset, e.g. the DFUC challenge data or a Kaggle
healthy-vs-ulcer foot/skin patch dataset. **Verify its license and access terms first** and
cite it in `docs/model_card.md`. For the DFU download (folders `Patches/Normal(Healthy skin)` and `Patches/Abnormal(Ulcer)`),
`ml/prepare_dfu.py` does everything: duplicate removal, near-duplicate grouping, split, and a
`manifest.csv`. For another dataset arranged as `raw/healthy`, `raw/ulcer`, use `ml/split_dataset.py`.
If the dataset only has bounding-box labels (detection), crop ulcer regions as `ulcer` and
ulcer-free skin as `healthy`, and say so in the model card.

## 2. Run (Colab GPU recommended)
```bash
pip install -r requirements-ml.txt
python -m ml.prepare_dfu --src path/to/DFU --dst data    # dedupe + group-aware split -> data/dfu/
python -m ml.train --data data/dfu --epochs 15            # -> models/foot_cls.pt
python -m ml.evaluate --data data/dfu                     # -> models/metrics_test.json
```
Then copy the numbers from `models/metrics_test.json` into `docs/model_card.md` and update
`docs/requirements_status.md`.

## 3. Pipeline smoke test (NOT results)
```bash
python -m ml.make_synthetic_dataset
python -m ml.train --data data/dfu_synthetic --epochs 2
python -m ml.evaluate --data data/dfu_synthetic
```
The synthetic task is trivial (red square or not). Never report these metrics.

## 4. Use in the app
Put `models/foot_cls.pt` where the API runs (or set `MODEL_PATH`). `app/model.py` loads it
automatically; without it the app falls back to the heuristic.

## Design choices
- MobileNetV3-small: small, fast on CPU, deployable on a phone later.
- No hue augmentation: colour is part of the signal.
- Threshold chosen on the validation set for 90% sensitivity (missing a lesion is worse than a
  false alarm); never tuned on test.
- Baseline comparison (redness heuristic) reported on the same test set.
