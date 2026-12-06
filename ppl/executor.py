"""Run a verified PPL workflow against Gemini, one step at a time.

* Each step's declared output type becomes a JSON response_schema, so Gemini must return that shape.
* The step's token_limit becomes max_output_tokens for that call.
* The step's retry count is how many extra tries it gets if the output is not valid JSON
  of the right shape.
Only call run_workflow() on a program that passed frontend.check().
"""
import json

from lark import Tree, Token

from .diagnostics import Diagnostic
from .frontend import steps_of
from .llm import GeminiClient

PRIMS = {"Text": "STRING", "Int": "INTEGER", "Float": "NUMBER", "Number": "NUMBER", "Bool": "BOOLEAN"}
PY = {"Text": str, "Int": int, "Float": (int, float), "Number": (int, float), "Bool": bool}


class PipelineError(Exception):
    def __init__(self, diagnostic):
        super().__init__(str(diagnostic))
        self.diagnostic = diagnostic


def types_of(tree):
    out = {}
    for d in tree.children:
        if isinstance(d, Tree) and d.data == "type_decl":
            kids = d.children
            out[str(kids[0])] = {str(kids[i]): kids[i + 1] for i in range(1, len(kids), 2)}
    return out


def to_schema(t, types):
    """Turn a PPL type into a Gemini response schema (OpenAPI subset)."""
    if isinstance(t, Token):
        if str(t) in PRIMS:
            return {"type": PRIMS[str(t)]}
        if str(t) in types:
            fields = types[str(t)]
            return {"type": "OBJECT",
                    "properties": {k: to_schema(v, types) for k, v in fields.items()},
                    "required": list(fields)}
    if isinstance(t, Tree):
        if t.data == "list_type":
            return {"type": "ARRAY", "items": to_schema(t.children[0], types)}
        if t.data == "optional_type":
            return {**to_schema(t.children[0], types), "nullable": True}
        if t.data == "map_type":
            return {"type": "OBJECT"}  # free-form keys; values checked by validate()
        if t.children and all(isinstance(c, Token) and c.type == "STRING" for c in t.children):
            return {"type": "STRING", "enum": [str(c)[1:-1] for c in t.children]}
    return {"type": "STRING"}


def validate(value, t, types):
    if isinstance(t, Token) and str(t) in PY:
        return isinstance(value, PY[str(t)])
    if isinstance(t, Token) and str(t) in types:
        return isinstance(value, dict) and all(k in value and validate(value[k], ft, types)
                                               for k, ft in types[str(t)].items())
    if isinstance(t, Tree):
        if t.data == "list_type":
            return isinstance(value, list) and all(validate(v, t.children[0], types) for v in value)
        if t.data == "optional_type":
            return value is None or validate(value, t.children[0], types)
        if t.data == "map_type":
            return isinstance(value, dict) and all(validate(v, t.children[0], types) for v in value.values())
        return value in [str(c)[1:-1] for c in t.children]
    return True


class Runner:
    def __init__(self, tree, client=None, log=print):
        self.tree, self.client, self.log = tree, client or GeminiClient(), log
        self.types, self.steps = types_of(tree), steps_of(tree)
        self.trace = []

    def call_step(self, name, args):
        if name not in self.steps:
            raise PipelineError(Diagnostic("runtime", "E_UNKNOWN_STEP", f"no step named '{name}'"))
        s = self.steps[name]
        if len(args) != len(s["params"]):
            raise PipelineError(Diagnostic("runtime", "E_ARITY",
                                           f"'{name}' takes {len(s['params'])} argument(s), got {len(args)}"))
        inputs = {p: v for (p, _), v in zip(s["params"], args)}
        prompt = s["prompt"] + "\n\nInputs (JSON):\n" + json.dumps(inputs, indent=1)
        is_text = isinstance(s["out"], Token) and str(s["out"]) == "Text"
        schema = None if is_text else to_schema(s["out"], self.types)
        for attempt in range(1 + s["retry"]):
            r = self.client.generate(prompt, schema=schema, max_tokens=s["token_limit"],
                                     temperature=0.1 + 0.2 * attempt, tag=f"step:{name}:try{attempt}")
            try:
                value = r.text if is_text else json.loads(r.text)
            except json.JSONDecodeError:
                value = None
            ok = value is not None and validate(value, s["out"], self.types)
            self.trace.append({"step": name, "attempt": attempt, "ok": ok, "cached": r.cached,
                               "tokens": r.prompt_tokens + r.completion_tokens})
            self.log(f"  step {name} (try {attempt + 1}): {'ok' if ok else 'bad output'}"
                     f"{' [cache]' if r.cached else ''}")
            if ok:
                return value
        raise PipelineError(Diagnostic("runtime", "E_STEP_OUTPUT",
                                       f"step '{name}' did not return a valid {s['out']} after {1 + s['retry']} tries",
                                       "raise retry or simplify the prompt"))

    # -- expressions -------------------------------------------------------
    def eval(self, e, env):
        if isinstance(e, Token):
            if e.type == "STRING":
                return str(e)[1:-1]
            if e.type == "NUMBER":
                return float(e) if "." in e else int(e)
            if e.type == "NAME":
                if str(e) not in env:
                    raise PipelineError(Diagnostic("runtime", "E_UNDEFINED", f"'{e}' is not defined"))
                return env[str(e)]
        d = e.data
        if d == "field_access":
            v = self.eval(e.children[0], env)
            for f in e.children[1:]:
                v = v.get(str(f)) if isinstance(v, dict) else None
            return v
        if d == "comparison":
            a, op, b = self.eval(e.children[0], env), str(e.children[1]), self.eval(e.children[2], env)
            if op in ("==", "!="):
                return (a == b) if op == "==" else (a != b)
            try:
                return {"<": lambda: a < b, ">": lambda: a > b, "<=": lambda: a <= b, ">=": lambda: a >= b}[op]()
            except TypeError:
                raise PipelineError(Diagnostic("runtime", "E_COMPARE", f"cannot compare {a!r} {op} {b!r}",
                                               "check the step's output type"))
        if d == "not_op":
            return not self.eval(e.children[0], env)
        if d == "and_expr":
            return all(self.eval(c, env) for c in e.children)
        if d == "or_expr":
            return any(self.eval(c, env) for c in e.children)
        if d == "call":
            args = [self.eval(a, env) for a in e.children[1:] if a is not None]
            return self.call_step(str(e.children[0]), args)
        raise PipelineError(Diagnostic("runtime", "E_EXPR", f"cannot evaluate {d}"))

    def run_block(self, block, env):
        for st in block.children:
            if st.data == "let_stmt":
                env[str(st.children[0])] = self.eval(st.children[1], env)
            elif st.data == "return_stmt":
                return True, self.eval(st.children[0], env)
            elif st.data == "if_stmt":
                cond, then_b, else_b = st.children
                branch = then_b if self.eval(cond, env) else else_b
                if branch is not None:
                    done, val = self.run_block(branch, env)
                    if done:
                        return True, val
        return False, None

    def run(self, workflow=None, inputs=None):
        wfs = {str(d.children[0]): d for d in self.tree.children
               if isinstance(d, Tree) and d.data == "workflow_decl"}
        if not wfs:
            raise PipelineError(Diagnostic("runtime", "E_NO_WORKFLOW", "program has no workflow"))
        wf = wfs[workflow] if workflow else list(wfs.values())[0]
        params = [c for c in wf.children[1:] if isinstance(c, Tree) and c.data == "param"]
        inputs = inputs or {}
        env = {}
        for p in params:
            pname = str(p.children[0])
            if pname not in inputs:
                raise PipelineError(Diagnostic("runtime", "E_MISSING_INPUT", f"workflow needs input '{pname}'"))
            env[pname] = inputs[pname]
        _, value = self.run_block(wf.children[-1], env)
        return value
