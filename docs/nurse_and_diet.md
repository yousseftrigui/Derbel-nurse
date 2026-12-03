# Derbel Nurse (RAG chatbot) and daily diet suggestions

## What they do
- **Daily suggestions** (`app/diet.py`): rules over today's glucose readings, meals and activity.
  Each suggestion shows the variables that triggered it ("Why") and a knowledge-base source.
  No LLM, so the logic is auditable and testable.
- **Derbel Nurse** (`app/nurse.py`): a warm chat companion. It retrieves notes from `knowledge/`
  (BM25 in `app/rag.py`), receives today's patient data, and answers with an LLM. It comforts first,
  then explains what it notices in plain words.
- **Doctor's plan** (`PUT /plan/{id}`): the prescribed guidance is shown first and given to the
  chatbot as the priority rule. Spec: "distinguish prescribed plans from project assumptions".

## Safety design (outside the LLM, tested in `tests/test_nurse_diet.py`)
| Layer | Behaviour |
|---|---|
| Crisis words (self-harm) | Fixed supportive message, no LLM |
| Emergency words (unconscious, seizure, chest pain...) | Fixed "get urgent help" message, no LLM |
| Low reading today | Urgent card, always first; points to the care team's low-sugar plan |
| Output filter | Replies containing doses, "stop/skip medication", or diagnostic claims are replaced |
| Foot flagged | Movement advice becomes "ask your doctor first" |
| LLM down or no key | Offline template reply, the app keeps working |
| Identity | Says it is an AI, not a nurse or doctor |

## Setup
```
set ANTHROPIC_API_KEY=your_key        (Windows cmd; never commit the key)
set NURSE_MODEL=claude-sonnet-5-5     (optional; default shown)
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```
Without a key the chat works in offline mode. Use synthetic data only: with a key, today's data
is sent to the LLM provider.

## What a clinician or dietitian must review before the demo
1. Every file in `knowledge/` (marked DRAFT) and add exact citations.
2. Thresholds in `app/diet.py` (low 70 mg/dL, high 180, urgent high 300 are assumptions).
3. The Tunisian food notes (qualitative, no carbohydrate grams on purpose).
4. The emergency number (SAMU 190) in `app/safety.py`.

## Limits
Retrieval is keyword-based (English notes with some French keywords), Arabic is not indexed,
no multi-day trend advice, no portion or carb counting, not clinically validated.
