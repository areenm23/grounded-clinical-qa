"""No network: a scripted fake model exercises the repair, refusal and failure paths."""
import json, time
import pytest
from app.chunking import split_section, load_corpus
from app.guardrails import parse
from app.llm import GeminiClient, LLMError
from app.phi import mask
from app.service import Service, ROOT
from app.tools import calculator, run_tool

DOC = "note_001_diabetes_ckd"
Q = "type 2 diabetes with diabetic chronic kidney disease stage 3a"


class Fake:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def generate(self, system, contents, tools=None):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        part = {"functionCall": r} if isinstance(r, dict) else {"text": r}
        return {"role": "model", "parts": [part]}, {}, "fake"


def answer(**kw):
    base = {"status": "answered", "answer": f"Linked to diabetes [{DOC}#4].",
            "citations": [{"chunk_id": f"{DOC}#4", "quote": "Type 2 diabetes with diabetic chronic kidney disease"}]}
    return json.dumps({**base, **kw})


def svc(*replies, **kw):
    return Service(client=Fake(*replies), use_embeddings=False, **kw)


def test_good_answer():
    r = svc(answer()).ask(Q, DOC)
    assert r.status == "answered" and r.confidence == "high" and not r.repaired


def test_truncated_json_is_repaired():
    r = svc(answer()[:40], answer()).ask(Q, DOC)
    assert r.status == "answered" and r.repaired and r.confidence == "medium"


def test_unexpected_field_twice_is_withheld():
    bad = answer(severity="high")
    r = svc(bad, bad).ask(Q, DOC)
    assert r.status == "needs_review" and not r.citations and "severity" in r.review_reasons[0]


def test_fabricated_quote_and_code_are_withheld():
    bad = answer(codes=["N18.6"], citations=[{"chunk_id": f"{DOC}#4", "quote": "end stage renal disease"}])
    r = svc(bad, bad).ask(Q, DOC)
    assert r.status == "needs_review" and r.codes == []
    assert any("N18.6" in x for x in r.review_reasons)


def test_empty_retrieval_skips_model():
    s = svc()
    r = s.ask("zebra volcano saxophone")
    assert r.status == "insufficient_evidence" and s.client.calls == 0


def test_rate_limit_surfaces_as_error():
    r = svc(LLMError("HTTP 429")).ask(Q, DOC)
    assert r.status == "error" and r.requires_human_review


def test_tool_timeout_lowers_confidence():
    slow = {"icd10_lookup": lambda term: time.sleep(5)}
    assert run_tool("icd10_lookup", {"term": "x"}, slow, timeout=0.05) == {"error": "tool timeout"}
    r = svc({"name": "icd10_lookup", "args": {"term": "x"}}, answer(),
            registry={"icd10_lookup": lambda term: 1 / 0}).ask(Q, DOC)
    assert r.confidence == "low" and r.requires_human_review


def test_other_patients_are_never_retrieved():
    r = svc(answer()).ask(Q, DOC)
    assert all(x["chunk_id"].startswith(DOC) or not x["chunk_id"].startswith("note_") for x in r.retrieved)


def test_chunking_overlap_and_ids():
    parts = split_section("One two three four. Five six seven eight. Nine ten.", max_words=8)
    assert len(parts) == 2 and parts[1].startswith("Five six")
    ids = [c.chunk_id for c in load_corpus(ROOT / "corpus")]
    assert len(ids) == len(set(ids))


def test_phi_mask_and_calculator():
    assert "MOCK-100001" not in mask("MRN: MOCK-100001. DOB: 1958-02-01.")
    assert calculator("121 / (1.7 * 1.7)")["result"] == 41.8685
    with pytest.raises(ValueError):
        calculator("__import__('os')")


def test_parse_accepts_code_fences():
    assert parse("```json\n" + answer() + "\n```")[1] is None


def test_client_retries_then_raises(monkeypatch):
    import urllib.error, urllib.request
    seen = []

    def boom(*a, **k):
        seen.append(1)
        raise urllib.error.HTTPError("u", 429, "slow down", {}, None)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    with pytest.raises(LLMError):
        GeminiClient(retries=3, sleep=lambda s: None)._post("x", {})
    assert len(seen) == 3


def test_code_prefix_does_not_count_as_support():
    lookup = {"name": "icd10_lookup", "args": {"term": "chronic kidney disease stage 3a"}}
    bad = answer(codes=["N18.3"])
    r = svc(lookup, bad, bad).ask(Q, DOC)
    assert r.status == "needs_review" and any("N18.3 " in x for x in r.review_reasons)
