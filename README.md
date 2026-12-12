# Grounded clinical Q&A

Ask questions over clinical notes, coding guidelines and payer policies. The answer comes back as schema-validated
JSON with verbatim citations, and the service refuses when the documents do not support one.

**All patients, documents, policies and code tables here are synthetic.** This is a demo, not a medical tool. Do not send real patient data to it.

## What it does
- Section-aware chunking and in-memory embedding search, with a TF-IDF fallback if embeddings fail.
- Real tool calling (ICD-10 lookup, calculator) with timeouts.
- Code, not the model, checks every citation, quote and medical code; one repair pass, then the draft is withheld.
- Identifier masking before any API call (a demonstration, not de-identification).

## Quick start
Python 3.11 or newer.
```bash
pip install -r requirements.txt
cp .env.example .env      # add a Gemini API key
python -m app ask "What ICD-10 codes are supported for patient A's diabetes and kidney disease?" --doc note_001_diabetes_ckd
```
The tests need no key and no network:
```bash
python -m pytest -q
```

## Evaluation
`python -m eval.run_eval` (and `--set holdout`) scores status, codes, citations, content and tool use.

| Prompt | Development (11) | Holdout (5) | First drafts rejected by checks (of 16) |
|---|---|---|---|
| v1 | 10 | 5 | 12 |
| v2 | 10 | 5 | 0 |
| v3 (default) | 10 | 5 | 1 |

The set is small and written by the author, so treat it as a regression check, not as evidence of clinical accuracy.
[PROMPTS.md](PROMPTS.md) explains each change and [ARCHITECTURE.md](ARCHITECTURE.md) covers design and limitations.
