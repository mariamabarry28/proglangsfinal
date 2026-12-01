"""Generate a PPL program from English, verify it, and repair it.

condition "a": Gemini writes PPL text; our parser + checks verify it.
repair=True  : Condition (c). On failure, diagnostics go back to Gemini, max 3 retries.

Condition (b) (Gemini fills the Pydantic AST through response_schema) needs Mariama's AST
models. generate_ast_json() is ready for them: pass her root model class as `ast_model`.
"""
import re
from dataclasses import dataclass, field

from . import config, prompts
from .frontend import check, grammar_text
from .llm import GeminiClient


@dataclass
class Attempt:
    program: str
    diagnostics: list
    prompt_tokens: int
    completion_tokens: int
    cached: bool


@dataclass
class GenerationResult:
    request: str
    condition: str
    verified: bool
    program: str
    tree: object
    attempts: list = field(default_factory=list)

    @property
    def retries(self):
        return max(0, len(self.attempts) - 1)

    @property
    def tokens(self):
        return sum(a.prompt_tokens + a.completion_tokens for a in self.attempts)

    def summary(self):
        return {"request": self.request, "condition": self.condition, "verified": self.verified,
                "retries": self.retries, "tokens": self.tokens,
                "syntax_ok_first_try": not any(d.phase == "syntax" for d in self.attempts[0].diagnostics),
                "final_diagnostics": [d.to_dict() for d in self.attempts[-1].diagnostics]}


def strip_fences(text):
    text = text.strip()
    m = re.match(r"^```[a-zA-Z]*\n(.*?)\n?```$", text, re.S)
    return m.group(1).strip() if m else text


def generate_program(request, client=None, repair=False, max_retries=None, budget=None):
    client = client or GeminiClient()
    max_retries = config.MAX_RETRIES if max_retries is None else max_retries
    budget = budget or config.PIPELINE_TOKEN_BUDGET
    system = prompts.system_prompt(grammar_text(), budget)
    result = GenerationResult(request, "c" if repair else "a", False, "", None)

    prompt = prompts.request_prompt(request)
    for attempt in range(1 + (max_retries if repair else 0)):
        r = client.generate(prompt, system=system, tag=f"gen:{result.condition}:try{attempt}")
        program = strip_fences(r.text)
        tree, diags = check(program, budget)
        result.attempts.append(Attempt(program, diags, r.prompt_tokens, r.completion_tokens, r.cached))
        result.program, result.tree = program, tree
        if not diags:
            result.verified = True
            break
        prompt = prompts.repair_prompt(request, program, diags)
    return result


def generate_ast_json(request, ast_model, client=None):
    """Condition (b): Gemini returns JSON matching Mariama's Pydantic AST; syntax errors cannot happen.
    Returns (ast_object_or_None, error_or_None, LLMResult)."""
    client = client or GeminiClient()
    system = prompts.system_prompt(grammar_text(), config.PIPELINE_TOKEN_BUDGET) + \
        "\nInstead of PPL text, return the program as JSON matching the given schema."
    r = client.generate(prompts.request_prompt(request), system=system, schema=ast_model, tag="gen:b")
    try:
        return ast_model.model_validate_json(r.text), None, r
    except Exception as e:  # pydantic.ValidationError
        return None, str(e), r
