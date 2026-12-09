"""Bridge to Mariama's half (grammar, parser, analyzer) plus the budget checks that pair
with the Gemini layer.

check(source) -> (tree, diagnostics). An empty diagnostics list means the program is verified.

* Syntax: parsed with grammar.ppl via Lark. Errors become E_SYNTAX diagnostics.
* Semantics: Mariama's analyzer.py (SemanticAnalyzer) does types, scopes, fields, enums, calls.
* Pipeline checks (this file): prompt placeholders must be parameters, every path must return.
* Budget checks (this file): retry cap and the pipeline-wide token budget. They pair with
  her token_limit option, and they run on the parse tree, so they work before her AST lands.
"""
import re
from functools import lru_cache

from lark import Lark, Tree, Token
from lark.exceptions import UnexpectedInput, LarkError

from . import config
from .diagnostics import Diagnostic


@lru_cache(maxsize=4)
def get_parser(path=None):
    path = path or config.GRAMMAR_PATH
    with open(path) as f:
        return Lark(f.read(), parser="earley", propagate_positions=True)


def grammar_text(path=None):
    with open(path or config.GRAMMAR_PATH) as f:
        return f.read()


def parse(source, path=None):
    try:
        return get_parser(path).parse(source), []
    except UnexpectedInput as e:
        expected = sorted(getattr(e, "expected", None) or getattr(e, "allowed", None) or [])
        names = {t.name: t.pattern.value for t in get_parser(path).terminals}
        expected = sorted({names.get(x, x) if x.startswith("__ANON") or x.startswith("__anon") else x for x in expected})
        expected = [x.lower() if x.isupper() and len(x) > 1 and x not in ("NAME", "STRING", "INT", "NUMBER") else x for x in expected]
        line_text = source.splitlines()[e.line - 1] if getattr(e, "line", 0) and e.line > 0 else ""
        snippet = line_text[max(0, e.column - 20): e.column + 20].strip() if line_text else ""
        hint = ("expected one of: " + ", ".join(expected[:8])) if expected else "check braces, ; and the order prompt/retry/token_limit"
        return None, [Diagnostic("syntax", "E_SYNTAX", f"unexpected input near: {snippet!r}", hint,
                                 getattr(e, "line", None), getattr(e, "column", None))]
    except LarkError as e:
        return None, [Diagnostic("syntax", "E_SYNTAX", str(e).splitlines()[0], "")]


def steps_of(tree):
    """{name: {"params": [(name, type)], "out": type, "prompt": str, "retry": int, "token_limit": int|None}}"""
    out = {}
    for d in tree.children:
        if isinstance(d, Tree) and d.data == "step_decl":
            name = str(d.children[0])
            params, rest = [], d.children[1:]
            while rest and (rest[0] is None or (isinstance(rest[0], Tree) and rest[0].data == "param")):
                if rest[0] is not None:
                    params.append((str(rest[0].children[0]), rest[0].children[1]))
                rest = rest[1:]
            out_type, prompt, retry, limit = rest[0], rest[1], rest[2], rest[3]
            out[name] = {"params": params, "out": out_type,
                         "prompt": str(prompt.children[0])[1:-1],
                         "retry": int(retry.children[0]) if retry is not None else 0,
                         "token_limit": int(limit.children[0]) if limit is not None else None,
                         "line": getattr(d.meta, "line", None)}
    return out


def budget_checks(tree, budget=None):
    budget = budget or config.PIPELINE_TOKEN_BUDGET
    diags, total = [], 0
    for name, s in steps_of(tree).items():
        if s["retry"] > config.MAX_STEP_RETRY:
            diags.append(Diagnostic("semantic", "E_RETRY_CAP",
                                    f"step '{name}' declares retry: {s['retry']}",
                                    f"use retry: {config.MAX_STEP_RETRY} or less", s["line"]))
        if s["token_limit"] is not None:
            if s["token_limit"] <= 0:
                diags.append(Diagnostic("semantic", "E_TOKEN_LIMIT",
                                        f"step '{name}' has token_limit {s['token_limit']}",
                                        "token_limit must be a positive number", s["line"]))
            # worst case: every attempt (1 + retries) uses the full limit
            total += s["token_limit"] * (1 + s["retry"])
    if total > budget:
        diags.append(Diagnostic("semantic", "E_TOKEN_BUDGET",
                                f"worst-case output tokens {total} exceed the pipeline budget of {budget}",
                                "lower token_limit or retry on the largest steps"))
    return diags


# Repair hints for Mariama's analyzer codes. Her Diagnostic has no hint field, and the repair
# loop works better when Gemini is told how to fix the error, not just what broke.
HINTS = {
    "UNKNOWN_TYPE": "declare the type with `type Name { field: Type }` before using it",
    "RETRY_LIMIT_EXCEEDED": "use retry: 3 or less",
    "TOKEN_LIMIT_EXCEEDED": "lower this step's token_limit",
    "TYPE_MISMATCH": "pass a value whose type matches the step's parameter or the workflow's return type",
    "UNDEFINED_VARIABLE": "bind the variable with `let name = step(...);` before using it",
    "UNDEFINED_STEP": "declare the step before calling it, or call a step that exists",
    "ARG_COUNT_MISMATCH": "pass exactly one argument per declared parameter",
    "UNKNOWN_FIELD": "only read fields that the type declares",
    "INVALID_ENUM_VALUE": "compare against one of the enum's declared values",
}


def mariama_analyzer(tree):
    """Mariama's semantic analyzer (analyzer.py at the repo root), converted to our Diagnostic."""
    try:
        import analyzer
    except ImportError:
        return None
    if hasattr(analyzer, "SemanticAnalyzer"):
        raw = analyzer.SemanticAnalyzer().analyze(tree) or []
    else:
        raw = analyzer.analyze(tree) or []
    out = []
    for d in raw:
        code = getattr(d, "error_code", None) or (d.get("error_code") if isinstance(d, dict) else "E_SEMANTIC")
        msg = getattr(d, "message", None) or (d.get("message", "") if isinstance(d, dict) else str(d))
        line = getattr(d, "line", None) if not isinstance(d, dict) else d.get("line")
        phase = getattr(d, "phase", None) or "semantic"
        out.append(Diagnostic(phase, code, msg, HINTS.get(code, ""), line))
    return out


PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def pipeline_checks(tree):
    """Data-flow checks on top of the analyzer (Track 6: data flows cleanly between prompts).
    * E_UNKNOWN_PLACEHOLDER: a prompt uses {x} but the step has no parameter x, so Gemini would
      get a literal "{x}" instead of data.
    * E_MISSING_RETURN: some path through the workflow ends without a return.
    """
    diags = []
    for name, s in steps_of(tree).items():
        params = {p for p, _ in s["params"]}
        for ph in PLACEHOLDER.findall(s["prompt"]):
            if ph not in params:
                diags.append(Diagnostic("semantic", "E_UNKNOWN_PLACEHOLDER",
                                        f"step '{name}' prompt uses {{{ph}}} but '{ph}' is not a parameter",
                                        f"add a parameter '{ph}' or use one of: {', '.join(sorted(params)) or 'none'}",
                                        s["line"]))
    for d in tree.children:
        if isinstance(d, Tree) and d.data == "workflow_decl" and not _always_returns(d.children[-1]):
            diags.append(Diagnostic("semantic", "E_MISSING_RETURN",
                                    f"workflow '{d.children[0]}' can finish without returning a value",
                                    "end every branch with `return ...;` or add a return after the if",
                                    getattr(d.meta, "line", None)))
    return diags


def _always_returns(block):
    for st in block.children:
        if st.data == "return_stmt":
            return True
        if st.data == "if_stmt":
            _, then_b, else_b = st.children
            if else_b is not None and _always_returns(then_b) and _always_returns(else_b):
                return True
    return False


# our budget code -> the analyzer code that already reports the same problem
_OVERLAP = {"E_RETRY_CAP": "RETRY_LIMIT_EXCEEDED"}


def check(source, budget=None):
    tree, diags = parse(source)
    if diags:
        return None, diags
    sem = mariama_analyzer(tree) or []
    seen = {d.error_code for d in sem}
    ours = [d for d in budget_checks(tree, budget) + pipeline_checks(tree)
            if _OVERLAP.get(d.error_code) not in seen]
    return tree, sem + ours
