# Safety, confidentiality and limitations

## Boundaries
- No autonomous diagnosis, triage, prescribing or treatment adjustment.
- Alerts only say "change detected, show your doctor" or "retake photo".
- Absence of an alert is NOT reassurance; the UI must say so.

## Tested sensitive / incomplete cases
- Implausible glucose or wrong unit → rejected with message (`tests/test_glucose.py`).
- Blurry or badly lit photo → `retake_photo`, not analyzed (`tests/test_foot_change.py`).
- No previous photo → baseline only, no comparison.
- Empty glucose history → explicit "No readings yet".

## Known limitations
- Heuristic redness comparison; sensitive to angle, lighting, skin tone, footwear marks.
- Not validated on real clinical images; no sensitivity/specificity claimed.
- Skin-tone bias not yet evaluated.
- Spot readings only, not CGM time-in-range.
- No authentication or encryption yet.

## Confidentiality
Synthetic data only. Real use would need consent, access control and compliance with
Tunisian Law No. 2004-63 and telemedicine rules (Decree 2022-318).
