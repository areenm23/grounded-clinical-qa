"""Tools the model can call. Mock data; executed by code with a timeout."""
import ast, operator
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

# (code, description, risk-adjusting in this MOCK table)
ICD10 = [
    ("E11.9", "type 2 diabetes mellitus without complications", True),
    ("E11.22", "type 2 diabetes mellitus with diabetic chronic kidney disease", True),
    ("N18.31", "chronic kidney disease stage 3a", True),
    ("N18.32", "chronic kidney disease stage 3b", True),
    ("N18.6", "end stage renal disease", True),
    ("I10", "essential primary hypertension", False),
    ("I12.9", "hypertensive chronic kidney disease with stage 1 through 4 chronic kidney disease", False),
    ("I50.22", "chronic systolic congestive heart failure", True),
    ("I50.23", "acute on chronic systolic congestive heart failure", True),
    ("I48.91", "unspecified atrial fibrillation", True),
    ("J44.9", "chronic obstructive pulmonary disease unspecified", True),
    ("J44.1", "chronic obstructive pulmonary disease with acute exacerbation", True),
    ("F33.1", "major depressive disorder recurrent moderate", True),
    ("E66.01", "morbid severe obesity due to excess calories", True),
    ("Z85.038", "personal history of other malignant neoplasm of large intestine", False),
]


def icd10_lookup(term):
    words = set(term.lower().replace("(", " ").replace(")", " ").replace(",", " ").split()) - {"of", "with", "the", "and"}
    scored = []
    for code, desc, ra in ICD10:
        if term.strip().upper() == code:
            return {"matches": [{"code": code, "description": desc, "mock_risk_adjusting": ra}]}
        overlap = len(words & set(desc.split()))
        if overlap:
            scored.append((overlap / len(words) + overlap / len(desc.split()), code, desc, ra))
    scored.sort(reverse=True)
    return {"matches": [{"code": c, "description": d, "mock_risk_adjusting": r} for _, c, d, r in scored[:4]]}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculator(expression):
    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError("only + - * / on numbers is allowed")
    return {"result": round(ev(ast.parse(expression, mode="eval").body), 4)}


REGISTRY = {"icd10_lookup": icd10_lookup, "calculator": calculator}
DECLARATIONS = [
    {"name": "icd10_lookup", "description": "Look up ICD-10-CM codes (mock table) for a condition documented in the notes.",
     "parameters": {"type": "OBJECT", "properties": {"term": {"type": "STRING"}}, "required": ["term"]}},
    {"name": "calculator", "description": "Evaluate arithmetic, e.g. BMI = weight_kg / (height_m * height_m).",
     "parameters": {"type": "OBJECT", "properties": {"expression": {"type": "STRING"}}, "required": ["expression"]}},
]
_POOL = ThreadPoolExecutor(max_workers=4)


def run_tool(name, args, registry=REGISTRY, timeout=3.0):
    """Never raises: failures come back as {"error": ...} so the model and the guardrails can react."""
    fn = registry.get(name)
    if fn is None:
        return {"error": f"unknown tool {name}"}
    try:
        return _POOL.submit(fn, **(args or {})).result(timeout=timeout)
    except FutureTimeout:
        return {"error": "tool timeout"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
