"""Graphviz flowchart (DAG) of a PromptGate workflow, built from the Pydantic AST.

No Python graphviz package needed: this writes DOT text. To get a picture:
    python -m ppl.viz examples/program1.ppl > out/program1.dot
    dot -Tpng out/program1.dot -o out/program1.png      # brew install graphviz
or paste the DOT into https://dreampuf.github.io/GraphvizOnline

Solid arrows are control flow (start -> step calls -> if diamond -> then/else -> return).
Dashed gray arrows are data flow (where a variable is made -> every step that reads it).
Pass `bad_steps` to color the steps a diagnostic names, so a rejected program shows where it broke.
"""
import sys

from pydantic import BaseModel

from .ast import Program, from_tree


class _Graph:
    def __init__(self, name):
        self.lines = [f'digraph "{name}" {{', '  rankdir=TB;',
                      '  node [fontname="Helvetica", fontsize=11];',
                      '  edge [fontname="Helvetica", fontsize=10];']
        self.n = 0

    def node(self, label, **attrs):
        self.n += 1
        nid = f"n{self.n}"
        a = ", ".join(f'{k}="{v}"' for k, v in {"label": label, **attrs}.items())
        self.lines.append(f"  {nid} [{a}];")
        return nid

    def edge(self, a, b, label=None, **attrs):
        if label:
            attrs["label"] = label
        a_ = (" [" + ", ".join(f'{k}="{v}"' for k, v in attrs.items()) + "]") if attrs else ""
        self.lines.append(f"  {a} -> {b}{a_};")

    def text(self):
        return "\n".join(self.lines + ["}"]) + "\n"


def _esc(s):
    return str(s).replace('"', '\\"')


def step_label(step_name, steps):
    """Second line of a step-call node: return type, retry and token_limit."""
    s = steps.get(step_name)
    if s is None:
        return "(undeclared step)"
    bits = [f"-> {s.returns.to_source()}"]
    if s.retry:
        bits.append(f"retry {s.retry}")
    if s.token_limit:
        bits.append(f"{s.token_limit} tok")
    return " | ".join(bits)


def _var_names(operand):
    """Variable an operand reads: 'review.feedback' -> 'review', a literal -> None."""
    if operand.kind in ("var", "field"):
        return operand.value.split(".")[0]
    return None


def _body(g, body, prev, ctx, edge_label=None):
    """Draw a list of statements. Returns the node(s) control falls out of (empty if it returned)."""
    tails = [(prev, edge_label)]
    for st in body:
        if st.kind == "let":
            call = st.call
            attrs = {"shape": "box", "style": "rounded"}
            if call.step in ctx["bad"]:
                attrs = {"shape": "box", "style": "rounded,filled", "fillcolor": "#fde2e1", "color": "#c5221f"}
            nid = g.node(_esc(f"{st.name} = {call.step}(" + ", ".join(a.value for a in call.args) + ")") +
                         "\\n" + _esc(step_label(call.step, ctx["steps"])), **attrs)
            reads = [_var_names(a) for a in call.args]
        elif st.kind == "return":
            nid = g.node(_esc(f"return {st.value.to_source()}"), shape="box", style="filled", fillcolor="#e8f0fe")
            reads = [_var_names(st.value)]
        else:  # if
            nid = g.node(_esc(st.cond.to_source()), shape="diamond")
            reads = [_var_names(st.cond.left)] + ([_var_names(st.cond.right)] if st.cond.right else [])
        for t, lab in tails:
            g.edge(t, nid, lab)
        for v in dict.fromkeys(r for r in reads if r):          # data flow, once per variable
            src = ctx["defs"].get(v)
            if src and src != tails[0][0]:                      # skip when it is already the control edge
                g.edge(src, nid, style="dashed", color="gray50", arrowhead="open")
        if st.kind == "return":
            g.edge(nid, ctx["end"])
            return []
        if st.kind == "let":
            ctx["defs"][st.name] = nid
            tails = [(nid, None)]
            continue
        # if: both branches; whatever does not return falls through to the next statement
        then_tails = _body(g, st.then_body or [], nid, ctx, "true")
        if st.else_body:
            else_tails = _body(g, st.else_body, nid, ctx, "false")
        else:
            else_tails = [(nid, "false")]
        tails = then_tails + else_tails
    return tails


def to_dot(program: Program, workflow=None, bad_steps=()):
    """DOT text for one workflow (the first one by default)."""
    wf = next((w for w in program.workflows if w.name == workflow), program.workflows[0])
    g = _Graph(wf.name)
    start = g.node(_esc(f"{wf.name}(" + ", ".join(f"{p.name}: {p.type.to_source()}" for p in wf.params) + ")"),
                   shape="oval")
    end = g.node(_esc(f"output: {wf.returns.to_source()}"), shape="oval")
    ctx = {"steps": {s.name: s for s in program.steps}, "end": end, "bad": set(bad_steps),
           "defs": {p.name: start for p in wf.params}}
    for t, lab in _body(g, wf.body, start, ctx):
        g.edge(t, end, lab)
    return g.text()


def dot_for_source(source, workflow=None):
    """Parse, check, and draw. Steps named in a diagnostic message are drawn red."""
    from .frontend import check, parse
    tree, diags = parse(source)
    if diags:
        raise ValueError(str(diags[0]))
    program = from_tree(tree)
    _, diags = check(source)
    bad = {s.name for s in program.steps for d in diags if f"'{s.name}'" in d.message}
    return to_dot(program, workflow, bad)


def parse_tree_dot(tree, name="parse_tree"):
    """DOT for the raw Lark parse tree (rule nodes as ellipses, tokens as boxes)."""
    from lark import Tree as LTree
    g = _Graph(name)
    g.lines.append('  node [fontsize=10];')

    def walk(t):
        if isinstance(t, LTree):
            nid = g.node(t.data, shape="ellipse")
            for c in t.children:
                if c is not None:
                    g.edge(nid, walk(c))
            return nid
        return g.node(_esc(f"{t.type}: {t}"), shape="box", style="filled", fillcolor="#f1f3f4")
    walk(tree)
    return g.text()


def ast_dot(program: Program):
    """DOT for the Canonical AST (Pydantic models), so the report can show parse tree vs AST."""
    g = _Graph("ast")
    g.lines.append('  node [fontsize=10, shape="box", style="rounded"];')

    def walk(obj, label):
        if isinstance(obj, list):
            nid = g.node(_esc(f"{label} [{len(obj)}]"), shape="folder")
            for i, x in enumerate(obj):
                g.edge(nid, walk(x, f"{label}[{i}]"))
            return nid
        if isinstance(obj, BaseModel):
            leaves = {k: v for k, v in obj if v is not None and not isinstance(v, BaseModel)
                      and not isinstance(v, list)}
            text = type(obj).__name__ + "".join(f"\\n{k}: {_esc(v)}" for k, v in leaves.items())
            nid = g.node(text)
            for k, v in obj:
                if v is not None and (isinstance(v, BaseModel) or isinstance(v, list)):
                    if isinstance(v, list) and not v:
                        continue
                    g.edge(nid, walk(v, k), label=k)
            return nid
        return g.node(_esc(obj))
    walk(program, "Program")
    return g.text()


def render(dot_text, out_path):
    """Write DOT and, if Graphviz is installed, a PNG next to it. Returns the PNG path or None."""
    import shutil
    import subprocess
    from pathlib import Path
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".dot").write_text(dot_text)
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", "-Gdpi=150", str(out.with_suffix(".dot")), "-o", str(out.with_suffix(".png"))],
                       check=True)
        return out.with_suffix(".png")
    return None


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from .frontend import parse
    ap = argparse.ArgumentParser(description="Draw a PromptGate program with Graphviz")
    ap.add_argument("file")
    ap.add_argument("--workflow")
    ap.add_argument("--out", help="folder for .dot/.png files (flowchart, parse tree, AST); "
                                  "without it the flowchart DOT is printed")
    a = ap.parse_args()
    src = Path(a.file).read_text()
    if not a.out:
        print(dot_for_source(src, a.workflow), end="")
    else:
        stem = Path(a.out) / Path(a.file).stem
        tree, _ = parse(src)
        for kind, text in (("flow", dot_for_source(src, a.workflow)),
                           ("parse_tree", parse_tree_dot(tree)),
                           ("ast", ast_dot(from_tree(tree)))):
            png = render(text, f"{stem}_{kind}.dot")
            print(png or f"{stem}_{kind}.dot (install Graphviz for PNG)")
