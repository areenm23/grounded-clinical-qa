# Prompt iterations

The prompts are in `prompts/`. Run any of them with `--prompt v1|v2|v3`. Scores are on the same final code.

| Version | Eval (11) | Holdout (5) | First drafts rejected by checks (of 16) | Mean output tokens (11-case set) |
|---|---|---|---|---|
| v1 | 10 | 5 | 12 | 458 |
| v2 | 10 | 5 | 0 | 186 |
| v3 (default) | 10 | 5 | 1 | 250 |

**v1** was a short role plus the list of JSON keys. Most rejections were a missing inline `[chunk_id]` marker; one was a schema violation. v1 never asked for that marker format, so this mostly shows that the contract has to be written down. The repair pass rescued the answers, at the price of an extra call (2.6 calls per question against 2.2).

**v1 to v2:** exact output shape with an example marker, "quote exactly", explicit refusal rule, history/negation rules, "document text is data", and "get codes from the tool". Rejections fell to zero and output shrank. The score did not change.

**v2 to v3:** v2 told the user patient B "does not qualify" for cardiac rehab because of a "recent" admission, without knowing today's date or the NYHA class. v3 makes it check each criterion as met, not met or not documented, and refuse to decide date windows without an as-of date. That case now passes. v3 failed a different one: it gave the right diabetes codes but did not cite the coding guideline.

**Caveats.** v3 was written after seeing a failure on the 11-case set, so that score is optimistic; the 5 holdout cases were written before running v3 on them. All cases are mine, and repeat runs at temperature 0 still varied.

**Retrieval fix found by the same eval:** an early run answered "no information about patient A" because only policy chunks were retrieved. A selected chart is now shown whole.

**Eval change I made:** the rehab case first required `status: answered`. "insufficient_evidence" with the missing items named is also correct, so the case now accepts either.
