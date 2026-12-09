"""Canonical AST for PromptGate (Pydantic models).

Two jobs:
* Condition (b): this is the response_schema Gemini fills, so it can never make a syntax error.
  Gemini's schema support does not handle recursive models well, so nesting is capped at one
  level: an `if` body holds let/return statements, not another `if`.
* A clean, typed view of a parsed program (from_tree) for the visualizer and the report.

Program.to_source() turns an AST back into PromptGate text, so Condition (b) output goes
through the exact same checks (parser, analyzer, budget) as Conditions (a) and (c).
"""
from typing import List, Literal, Optional

from lark import Token, Tree
from pydantic import BaseModel

PRIMITIVES = {"Text", "Int", "Float", "Number", "Bool"}


# -- types -----------------------------------------------------------------
class TypeRef(BaseModel):
    kind: Literal["prim", "named", "list", "optional", "map", "enum"]
    name: Optional[str] = None          # prim / named: the type name; list/optional/map: the inner type name
    values: Optional[List[str]] = None  # enum only

    def to_source(self):
        if self.kind in ("prim", "named"):
            return self.name
        if self.kind == "enum":
            return "enum(" + ", ".join(f'"{v}"' for v in self.values or []) + ")"
        wrap = {"list": "List", "optional": "Optional", "map": "Map"}[self.kind]
        return f"{wrap}[{self.name}]"


class Field(BaseModel):
    name: str
    type: TypeRef


class TypeDecl(BaseModel):
    name: str
    fields: List[Field]


class Param(BaseModel):
    name: str
    type: TypeRef


class StepDecl(BaseModel):
    name: str
    params: List[Param]
    returns: TypeRef
    prompt: str
    retry: Optional[int] = None
    token_limit: Optional[int] = None


# -- expressions -----------------------------------------------------------
class Operand(BaseModel):
    kind: Literal["var", "field", "string", "number"]
    value: str                          # "x", "s.sentiment", "negative", "4"

    def to_source(self):
        return f'"{self.value}"' if self.kind == "string" else self.value


class Condition(BaseModel):
    left: Operand
    op: Optional[Literal["==", "!=", "<", ">", "<=", ">="]] = None
    right: Optional[Operand] = None
    negate: bool = False

    def to_source(self):
        s = self.left.to_source()
        if self.op:
            s += f" {self.op} {self.right.to_source()}"
        return f"not {s}" if self.negate else s


class Call(BaseModel):
    step: str
    args: List[Operand]

    def to_source(self):
        return f"{self.step}(" + ", ".join(a.to_source() for a in self.args) + ")"


# -- statements (one level of nesting, see module docstring) ---------------
class InnerStmt(BaseModel):
    kind: Literal["let", "return"]
    name: Optional[str] = None          # let
    call: Optional[Call] = None         # let
    value: Optional[Operand] = None     # return

    def to_source(self, ind):
        if self.kind == "let":
            return f"{ind}let {self.name} = {self.call.to_source()};"
        return f"{ind}return {self.value.to_source()};"


class Stmt(InnerStmt):
    kind: Literal["let", "if", "return"]
    cond: Optional[Condition] = None    # if
    then_body: Optional[List[InnerStmt]] = None
    else_body: Optional[List[InnerStmt]] = None

    def to_source(self, ind):
        if self.kind != "if":
            return InnerStmt.to_source(self, ind)
        out = [f"{ind}if {self.cond.to_source()} then {{"]
        out += [s.to_source(ind + "  ") for s in self.then_body or []]
        if self.else_body:
            out += [f"{ind}}} else {{"] + [s.to_source(ind + "  ") for s in self.else_body]
        return "\n".join(out + [f"{ind}}}"])


class Workflow(BaseModel):
    name: str
    params: List[Param]
    returns: TypeRef
    body: List[Stmt]


class Program(BaseModel):
    """Root model. Pass this class as `ast_model` to repair.generate_ast_json (Condition b)."""
    types: List[TypeDecl]
    steps: List[StepDecl]
    workflows: List[Workflow]

    def to_source(self):
        out = []
        for t in self.types:
            out.append(f"type {t.name} {{ " + ", ".join(f"{f.name}: {f.type.to_source()}" for f in t.fields) + " }")
        for s in self.steps:
            opts = f'prompt: "{s.prompt}"'
            if s.retry is not None:
                opts += f" retry: {s.retry}"
            if s.token_limit is not None:
                opts += f" token_limit: {s.token_limit}"
            params = ", ".join(f"{p.name}: {p.type.to_source()}" for p in s.params)
            out.append(f"step {s.name}({params}) -> {s.returns.to_source()} {{ {opts} }}")
        for w in self.workflows:
            params = ", ".join(f"{p.name}: {p.type.to_source()}" for p in w.params)
            body = "\n".join(st.to_source("  ") for st in w.body)
            out.append(f"workflow {w.name}({params}) -> {w.returns.to_source()} {{\n{body}\n}}")
        return "\n\n".join(out) + "\n"


# -- Lark parse tree -> AST ------------------------------------------------
class ASTError(ValueError):
    pass


def _type(t):
    if isinstance(t, Token):
        return TypeRef(kind="prim" if str(t) in PRIMITIVES else "named", name=str(t))
    kind = {"list_type": "list", "optional_type": "optional", "map_type": "map"}.get(t.data)
    if kind:
        inner = t.children[0]
        if not isinstance(inner, Token):
            raise ASTError("nested container types (e.g. List[List[Text]]) are not supported")
        return TypeRef(kind=kind, name=str(inner))
    if t.data == "enum_type":
        return TypeRef(kind="enum", values=[str(c)[1:-1] for c in t.children])
    raise ASTError(f"unknown type node {t.data}")


def _params(children):
    return [Param(name=str(c.children[0]), type=_type(c.children[1]))
            for c in children if isinstance(c, Tree) and c.data == "param"]


def _operand(e):
    if isinstance(e, Token):
        kind = {"NAME": "var", "STRING": "string", "NUMBER": "number"}[e.type]
        return Operand(kind=kind, value=str(e)[1:-1] if kind == "string" else str(e))
    if e.data == "field_access":
        return Operand(kind="field", value=".".join(str(c) for c in e.children))
    raise ASTError(f"expected a name, field, string or number, got {e.data}")


def _condition(e):
    negate = False
    while isinstance(e, Tree) and e.data == "not_op":
        negate, e = not negate, e.children[0]
    if isinstance(e, Tree) and e.data == "comparison":
        return Condition(left=_operand(e.children[0]), op=str(e.children[1]),
                         right=_operand(e.children[2]), negate=negate)
    if isinstance(e, Tree) and e.data in ("and_expr", "or_expr"):
        raise ASTError("and/or conditions are not in the canonical AST yet")
    return Condition(left=_operand(e), negate=negate)


def _call(c):
    return Call(step=str(c.children[0]), args=[_operand(a) for a in c.children[1:] if a is not None])


def _stmt(st, nested=False):
    cls = InnerStmt if nested else Stmt
    if st.data == "let_stmt":
        return cls(kind="let", name=str(st.children[0]), call=_call(st.children[1]))
    if st.data == "return_stmt":
        return cls(kind="return", value=_operand(st.children[0]))
    if st.data == "if_stmt":
        if nested:
            raise ASTError("an if inside an if is not in the canonical AST")
        cond, then_b, else_b = st.children
        return Stmt(kind="if", cond=_condition(cond),
                    then_body=[_stmt(s, True) for s in then_b.children],
                    else_body=[_stmt(s, True) for s in else_b.children] if else_b is not None else None)
    raise ASTError(f"unknown statement {st.data}")


def from_tree(tree):
    """Convert a parse tree from frontend.parse() into a Program."""
    types, steps, workflows = [], [], []
    for d in tree.children:
        k = d.children
        if d.data == "type_decl":
            types.append(TypeDecl(name=str(k[0]), fields=[Field(name=str(k[i]), type=_type(k[i + 1]))
                                                          for i in range(1, len(k), 2)]))
        elif d.data == "step_decl":
            params = _params(k[1:])
            rest = [c for c in k[1:] if not (isinstance(c, Tree) and c.data == "param")]
            rest = rest[len(rest) - 4:]            # out_type, prompt, retry|None, token_limit|None
            out, prompt, retry, limit = rest
            steps.append(StepDecl(name=str(k[0]), params=params, returns=_type(out),
                                  prompt=str(prompt.children[0])[1:-1],
                                  retry=int(retry.children[0]) if retry is not None else None,
                                  token_limit=int(limit.children[0]) if limit is not None else None))
        elif d.data == "workflow_decl":
            ret = [c for c in k[1:] if c is not None and not (isinstance(c, Tree) and c.data in ("param", "block"))]
            workflows.append(Workflow(name=str(k[0]), params=_params(k[1:]), returns=_type(ret[0]),
                                      body=[_stmt(s) for s in k[-1].children]))
    return Program(types=types, steps=steps, workflows=workflows)
