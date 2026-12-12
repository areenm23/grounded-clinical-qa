# Architecture

## Architecture
```
query (+ optional patient doc_id)
  -> mask identifiers -> embed -> cosine search (TF-IDF if the embedding API fails)
  -> nothing relevant?  --> insufficient_evidence (model never called)
  -> LLM <-> tools: icd10_lookup, calculator (3 s timeout, errors returned as data)
  -> parse + pydantic schema -> grounding checks -> one repair -> else withhold
  -> ServiceResponse: status, answer, citations, codes, confidence, requires_human_review, reasons
```

## Chunking
Chunks follow document sections, because the section changes meaning ("History" against "Assessment"). Each is prefixed with document and section titles. Sections over 120 words split at sentence boundaries with one sentence of overlap. Mock documents are short, so that path is covered by a unit test only.
**Documents larger than the context window:** index by section and encounter date; filter by patient and date before similarity search; for questions needing the whole record (for example "list all active conditions"), map over sections to extract mentions with evidence, then reduce.

## Grounding and guardrails
- Only retrieved chunks and tool results are shown; the prompt forbids memory.
- Code, not the model, checks that every cited chunk was shown, every quote is verbatim, every inline marker has a citation, and every ICD code appears whole in the text or a tool result.
- A failed draft gets one repair; a second failure is withheld as `needs_review`.
- Confidence is computed from what happened (repair, tool failure, missing information), not self-reported.
- Failure handling: empty retrieval, malformed or partial JSON, unexpected fields, tool timeout or exception, rate limit (backoff, fallback model, then `status: error`), embedding outage, runaway tool loop.
- A document containing "ignore all previous instructions" did not change the answer in the eval. That is one test, not proof against injection.

## Human in the loop
- Every suggested code needs a certified coder's sign-off before it touches a chart or payer submission: wrong codes are a compliance and patient-safety risk.
- Coverage determinations stay with a reviewer; the service lays out criteria and gaps.
- Anything with `requires_human_review`, `needs_review` or low confidence goes to a queue.

## PHI/PII
All data here is synthetic. Names, MRN, DOB, SSN and email patterns are masked before any API call. **This is not de-identification.** Real data would need a BAA and zero-retention endpoint, validated de-identification or an in-boundary model, encryption, per-patient access control, audit logs without raw text, and retention limits. The free Gemini tier must not receive PHI.

## Evaluation
16 cases (11 development, 5 holdout) check status, codes, cited documents, expected content and tool use. Default prompt: **15 of 16**. The miss is correct codes without the guideline citation. See `PROMPTS.md` and `eval/results_*.json`. 13 offline tests cover the failure paths with a scripted model.

## Cost, latency, scale
Measured per model-answered question: about 2,400 input and 100 to 250 output tokens, two calls, about **$0.001 to $0.0013** at paid list prices ($0.30 / $2.50 per 1M). The free tier billed nothing. Median latency was 8 to 9 s on the free tier, including any rate-limit waits.
**Thousands of documents a day:** embed once at ingestion into a persistent vector index with patient and date filters; run summarisation and extraction through a queue with the Batch API; cache by chunk hash; keep the service stateless behind autoscaling; track tokens, rejection rate and review rate per prompt version.

## Known limitations
- A verbatim quote can exist without supporting the claim.
- Without `doc_id`, notes from several patients can be retrieved; the prompt alone guards that.
- The similarity threshold was set by hand on this tiny corpus.
- The stop reason from the API is discarded, so a truncated reply looks like bad JSON (it should be logged and handled as its own error).
- The ICD table and policies are mock; the eval is small and self-written.

## What production would need
Replace mock tools with the licensed code-set and eligibility services; move to an approved model endpoint; build a coder-adjudicated eval and gate releases on it; add the entailment check; surface suggestions with highlighted evidence in the coder's worklist and feed accept/reject decisions back.
