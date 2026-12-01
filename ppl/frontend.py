"""Bridge to Mariama's half (grammar, parser, analyzer) plus the budget checks that pair
with the Gemini layer.

check(source) -> (tree, diagnostics). An empty diagnostics list means the program is verified.

* Syntax: parsed with grammar.ppl via Lark. Errors become E_SYNTAX diagnostics.
* Semantics: if Mariama's module `analyzer` exists with analyze(tree) -> list[Diagnostic-like],
  its results are used. Swap the import below to match her file and function names.
* Budget checks (this file): retry cap and the pipeline-wide token budget. They pair with
  her token_limit option, and they run on the parse tree, so they work before her AST lands.
"""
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


def mariama_analyzer(tree):
    """Call Mariama's semantic analyzer if it is in the repo. Adjust names to match hers."""
    try:
        import analyzer  # noqa: F401  (her module, at the repo root)
    except ImportError:
        return None
    raw = analyzer.analyze(tree) or []
    out = []
    for d in raw:
        if isinstance(d, Diagnostic):
            out.append(d)
        elif isinstance(d, dict):
            out.append(Diagnostic(d.get("phase", "semantic"), d.get("error_code", "E_SEMANTIC"),
                                  d.get("message", ""), d.get("hint", ""), d.get("line")))
        else:
            out.append(Diagnostic("semantic", "E_SEMANTIC", str(d)))
    return out


def check(source, budget=None):
    tree, diags = parse(source)
    if diags:
        return None, diags
    sem = mariama_analyzer(tree)
    diags = (sem or []) + budget_checks(tree, budget)
    return tree, diags
