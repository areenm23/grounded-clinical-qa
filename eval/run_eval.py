"""python -m eval.run_eval [--prompt v3] [--set holdout]  -> scored pass/fail table and eval/results_*.json"""
import argparse, json, re, time
from pathlib import Path
from app.service import Service

HERE = Path(__file__).parent


def check(case, r):
    """Returns the list of failed expectations."""
    fails = []
    allowed = case["status"].split("|")
    if r.status not in allowed:
        fails.append(f"status {r.status}, expected {case['status']}")
    if "codes" in case and set(r.codes) != set(case["codes"]):
        fails.append(f"codes {r.codes}")
    cited = [c.chunk_id for c in r.citations]
    fails += [f"no citation from {p}" for p in case.get("cites", []) if not any(c.startswith(p) for c in cited)]
    text = r.answer + (" " + " ".join(r.missing_information) if case.get("search_missing") else "")
    if "must_match" in case and not re.search(case["must_match"], text, re.I):
        fails.append("answer lacks expected content")
    if any(c.startswith(p) for p in case.get("forbidden_code_prefix", []) for c in r.codes):
        fails.append(f"forbidden code in {r.codes}")
    if "tool" in case and case["tool"] not in [t["name"] for t in r.tool_calls]:
        fails.append(f"{case['tool']} not called")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="v3")
    ap.add_argument("--set", default="cases", choices=["cases", "holdout"])
    a = ap.parse_args()
    svc = Service(prompt_version=a.prompt)
    rows = []
    for case in json.loads((HERE / f"{a.set}.json").read_text()):
        r = svc.ask(case["query"], case.get("doc"))
        fails = check(case, r)
        rows.append({"id": case["id"], "pass": not fails, "fails": fails, "response": r.model_dump()})
        print(f"{'PASS' if not fails else 'FAIL'}  {case['id']:20s} {r.status:22s} repaired={r.repaired} "
              f"{r.latency_ms}ms {'; '.join(fails)}", flush=True)
        time.sleep(4)
    resp = [x["response"] for x in rows]
    called = [x for x in resp if x["usage"]["llm_calls"]]
    lat = sorted(x["latency_ms"] for x in called)
    summary = {"prompt": a.prompt, "passed": sum(x["pass"] for x in rows), "total": len(rows),
               "first_draft_rejected": sum(bool(x["rejected_drafts"]) for x in resp),
               "errors": sum(x["status"] == "error" for x in resp),
               "mean_prompt_tokens": sum(x["usage"]["prompt_tokens"] for x in called) // max(1, len(called)),
               "mean_completion_tokens": sum(x["usage"]["completion_tokens"] for x in called) // max(1, len(called)),
               "mean_llm_calls": round(sum(x["usage"]["llm_calls"] for x in called) / max(1, len(called)), 2),
               "median_latency_ms": lat[len(lat) // 2] if lat else 0, "max_latency_ms": lat[-1] if lat else 0,
               "models": sorted({x["model"] for x in called})}
    print(json.dumps(summary))
    (HERE / f"results_{a.prompt}{'' if a.set == 'cases' else '_holdout'}.json").write_text(json.dumps({"summary": summary, "cases": rows}, indent=1))


if __name__ == "__main__":
    main()
