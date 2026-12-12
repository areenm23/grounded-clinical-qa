"""Minimal direct-identifier masking applied before any text leaves the machine.

This is a demonstration, NOT de-identification: HIPAA Safe Harbor covers 18 identifier types and free text needs a
validated de-identification service plus a BAA with the model provider."""
import re

PATTERNS = [
    (re.compile(r"\bMRN:?\s*[A-Z0-9\-]+", re.I), "MRN: [MRN]"),
    (re.compile(r"\bDOB:?\s*\d{4}-\d{2}-\d{2}", re.I), "DOB: [DOB]"),
    (re.compile(r"\bPatient name:\s*[^.\n]+", re.I), "Patient name: [NAME]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.\w+\b"), "[EMAIL]"),
]


def mask(text):
    for pat, repl in PATTERNS:
        text = pat.sub(repl, text)
    return text
