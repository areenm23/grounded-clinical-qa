"""Deterministic checks run on every model answer. The model's own claim of support is never trusted."""
import json, re
from pydantic import ValidationError
from .schema import ModelAnswer

ICD_RE = re.compile(r"\b[A-TV-Z]\d{2}(?:\.\d{1,4})?\b")


def _norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip(" .\"'")


def parse(text):
    """Returns (ModelAnswer | None, error). Tolerates code fences and surrounding prose, nothing else."""
    s = text.strip()
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b <= a:
        return None, "no complete JSON object (empty or truncated reply)"
    try:
        return ModelAnswer.model_validate(json.loads(s[a:b + 1])), None
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e.msg} at char {e.pos}"
    except ValidationError as e:
        return None, "schema violation: " + "; ".join(
            f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5])


def check_grounding(ans, chunks_by_id, tool_results):
    """chunks_by_id: only the chunks actually shown to the model. Returns a list of problems (empty = pass)."""
    insufficient = ans.status == "insufficient_evidence"
    problems = ["codes returned with insufficient_evidence"] if insufficient and ans.codes else []
    if not ans.citations and not insufficient:
        problems.append("answered without any citation")
    for c in ans.citations:
        if c.chunk_id not in chunks_by_id:
            problems.append(f"cites unknown chunk {c.chunk_id}")
        elif _norm(c.quote) not in _norm(chunks_by_id[c.chunk_id]):
            problems.append(f"quote not found verbatim in {c.chunk_id}")
    markers = [m.strip() for group in re.findall(r"\[([^\]]*#\d+[^\]]*)\]", ans.answer) for m in re.split(r"[,;]", group)]
    if not markers and not insufficient:
        problems.append("no inline [chunk_id] marker in answer")
    cited = {c.chunk_id for c in ans.citations}
    problems += [f"inline marker {m} has no matching citation" for m in markers if m not in cited]
    supported = set(ICD_RE.findall(" ".join(chunks_by_id.values()) + " " + json.dumps(tool_results)))  # whole codes only
    for code in sorted(set(ans.codes) | set(ICD_RE.findall(ans.answer))):
        if code not in supported:
            problems.append(f"code {code} is not in the retrieved text or any tool result")
    return problems
