# Model card: foot appearance scorer

**Status: TEMPLATE. Fill the TBD fields from `models/metrics_test.json` after training on real
data. Do not publish numbers you did not produce.**

| Item | Value |
|---|---|
| Task | Binary image classification (healthy vs ulcer); output = "lesion-like appearance" probability |
| Intended use | Flag appearance changes between daily photos for clinician review |
| Not for | Diagnosis, triage, grading, replacing podiatry or clinical exam |
| Architecture | MobileNetV3-small, ImageNet-pretrained, fine-tuned (`ml/train.py`) |
| Training data | TBD: dataset name, source, license, size, label definition, collection setting |
| Split | TBD: by image or by patient (state which; by-image can leak) |
| Threshold | Chosen on validation for 90% sensitivity (`ml/metrics.py`) |
| Test AUC (95% CI) | TBD |
| Baseline (redness heuristic) AUC | TBD |
| Sensitivity / specificity at threshold | TBD |
| Failure review | TBD: list from `misclassified_files`, with causes |

## Known limitations
- Public datasets may under-represent darker skin tones and Tunisian clinical settings; not evaluated.
- Dataset images are often clinic photos, unlike smartphone photos taken at home.
- Label noise and patch-style data can inflate metrics.
- Not clinically validated; no prospective testing.
- A low score is NOT reassurance. The UI must say so.

## Safety
Output wording is fixed ("review with your clinician"); there is no risk grade or advice.
