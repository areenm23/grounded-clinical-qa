"""Small Gemini REST client (stdlib): generate, embed, backoff on rate limits, model fallback."""
import json, os, time, urllib.error, urllib.request
from pathlib import Path

BASE = "https://generativelanguage.googleapis.com/v1beta/"
MODEL = os.environ.get("APP_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.environ.get("APP_FALLBACK_MODEL", "gemini-3.1-flash-lite")
EMBED_MODEL = "gemini-embedding-001"
RETRYABLE = (429, 500, 502, 503, 504)


class LLMError(RuntimeError):
    pass


def api_key():
    k = os.environ.get("GEMINI_API_KEY")
    env = Path(__file__).resolve().parent.parent / ".env"
    if not k and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                k = line.split("=", 1)[1].strip()
    return k


class GeminiClient:
    def __init__(self, retries=4, timeout=60, sleep=time.sleep):
        self.retries, self.timeout, self.sleep = retries, timeout, sleep

    def _post(self, path, body):
        key = api_key()
        if not key:
            raise LLMError("GEMINI_API_KEY is not set")
        req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                     headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        last = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if e.code not in RETRYABLE:
                    break
            except (urllib.error.URLError, TimeoutError) as e:
                last = f"network: {getattr(e, 'reason', e)}"
            if attempt < self.retries - 1:
                self.sleep(2 ** attempt * 2)
        raise LLMError(f"{path}: {last}")

    def generate(self, system, contents, tools=None):
        """Returns (content_dict, usage_dict, model_used)."""
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                "generationConfig": {"temperature": 0}}
        if tools:
            body["tools"] = [{"functionDeclarations": tools}]
        err = None
        for model in (MODEL, FALLBACK_MODEL):
            try:
                d = self._post(f"models/{model}:generateContent", body)
                content = (d.get("candidates") or [{}])[0].get("content") or {"role": "model", "parts": []}
                return content, d.get("usageMetadata", {}), model
            except LLMError as e:
                err = e
        raise err

    def embed(self, texts, task):
        reqs = [{"model": f"models/{EMBED_MODEL}", "content": {"parts": [{"text": t}]}, "taskType": task} for t in texts]
        d = self._post(f"models/{EMBED_MODEL}:batchEmbedContents", {"requests": reqs})
        return [e["values"] for e in d["embeddings"]]
