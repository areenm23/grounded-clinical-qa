"""retrieve -> (refuse early) -> model <-> tools -> parse -> ground-check -> repair once -> typed response."""
import time
from pathlib import Path
from .chunking import load_corpus
from .guardrails import parse, check_grounding
from .llm import GeminiClient, LLMError
from .phi import mask
from .retrieval import Retriever
from .schema import ServiceResponse
from .tools import DECLARATIONS, REGISTRY, run_tool

ROOT = Path(__file__).resolve().parent.parent
PROMPT_VERSION = "v3"
MAX_TOOL_ROUNDS = 4
MAX_REPAIRS = 1


class Service:
    def __init__(self, corpus_dir=ROOT / "corpus", client=None, prompt_version=PROMPT_VERSION, registry=REGISTRY,
                 use_embeddings=True, cache_dir=ROOT / ".cache"):
        self.client = client or GeminiClient()
        self.chunks = load_corpus(corpus_dir)
        self.retriever = Retriever(self.chunks, self.client if use_embeddings else None, cache_dir)
        self.prompt_version = prompt_version
        self.system = (ROOT / "prompts" / f"system_{prompt_version}.txt").read_text(encoding="utf-8")
        self.registry = registry

    def ask(self, query, doc_id=None):
        t0 = time.time()
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0}
        tool_log, retrieved, rejected, mode, model = [], [], [], "", ""

        def respond(status, answer, confidence, reasons, ans=None, review=True):
            ok = ans is not None and status in ("answered", "insufficient_evidence")  # verified citations only
            return ServiceResponse(
                query=query, status=status, answer=answer, confidence=confidence, requires_human_review=review,
                review_reasons=reasons, tool_calls=tool_log, retrieved=retrieved, retrieval_mode=mode,
                citations=ans.citations if ok else [], codes=ans.codes if ok else [],
                missing_information=ans.missing_information if ans else [], repaired=bool(rejected),
                rejected_drafts=rejected, model=model, prompt_version=self.prompt_version, usage=usage,
                latency_ms=int((time.time() - t0) * 1000))

        hits, mode = self.retriever.search(query, doc_id=doc_id)
        retrieved = [{"chunk_id": c.chunk_id, "score": round(s, 3)} for c, s in hits]
        if not hits:
            return respond("insufficient_evidence", "Nothing in the ingested documents is relevant to this question.",
                           "low", ["empty retrieval: model was not called"])

        shown = {c.chunk_id: mask(c.indexed_text) for c, _ in hits}
        context = "\n\n".join(f"<chunk id=\"{i}\">\n{t}\n</chunk>" for i, t in shown.items())
        contents = [{"role": "user", "parts": [{"text": f"CONTEXT:\n{context}\n\nQUESTION: {mask(query)}"}]}]
        tool_rounds = 0
        while True:
            try:
                content, u, model = self.client.generate(self.system, contents, DECLARATIONS)
            except LLMError as e:
                return respond("error", "The language model is unavailable; no answer was produced.", "low", [str(e)])
            usage["llm_calls"] += 1
            usage["prompt_tokens"] += u.get("promptTokenCount", 0)
            usage["completion_tokens"] += u.get("candidatesTokenCount", 0)
            parts = content.get("parts", [])
            calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if calls:
                tool_rounds += 1
                if tool_rounds > MAX_TOOL_ROUNDS:
                    return respond("needs_review", "Stopped: too many tool calls.", "low", ["tool loop limit"])
                contents.append(content)
                replies = []
                for call in calls:
                    result = run_tool(call["name"], call.get("args"), self.registry)
                    tool_log.append({"name": call["name"], "args": call.get("args"), "result": result})
                    reply = {"name": call["name"], "response": result}
                    if "id" in call:
                        reply["id"] = call["id"]
                    replies.append({"functionResponse": reply})
                contents.append({"role": "user", "parts": replies})
                continue

            ans, error = parse("".join(p.get("text", "") for p in parts))
            problems = [error] if error else check_grounding(ans, shown, [t["result"] for t in tool_log])
            if not problems:
                break
            rejected.append(problems)
            if len(rejected) > MAX_REPAIRS:
                return respond("needs_review", "The draft answer failed verification and was withheld.", "low",
                               problems, ans)
            contents.append(content if parts else {"role": "model", "parts": [{"text": "(empty)"}]})
            contents.append({"role": "user", "parts": [{"text":
                "Your reply was rejected:\n- " + "\n- ".join(problems) + "\nReturn only a corrected JSON object."}]})

        failed_tools = [t["name"] for t in tool_log if "error" in t["result"]]
        reasons = []
        if failed_tools:
            reasons.append("tool failed: " + ", ".join(failed_tools))
        if rejected:
            reasons.append("answer needed a repair pass")
        if ans.status == "insufficient_evidence":
            return respond("insufficient_evidence", ans.answer, "low", reasons or ["model found no support"], ans)
        if ans.missing_information:
            reasons.append("model reported missing information")
        confidence = "high" if not reasons else ("low" if failed_tools else "medium")
        if ans.codes:
            reasons.append("suggested codes need a certified coder's sign-off")
        return respond("answered", ans.answer, confidence, reasons, ans, review=bool(reasons))
