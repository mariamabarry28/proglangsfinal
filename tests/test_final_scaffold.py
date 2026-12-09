"""Offline tests for the AST (condition b), the Graphviz scaffold and the eval harness."""
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from ppl import ast  # noqa: E402
from ppl.frontend import check, parse  # noqa: E402
from ppl.llm import GeminiClient  # noqa: E402
from ppl.repair import generate_program_ast  # noqa: E402
from ppl.viz import to_dot  # noqa: E402
from test_gemini_side import FakeSDK  # noqa: E402

EX = ROOT / "examples"


def program(name):
    return ast.from_tree(parse((EX / f"{name}.ppl").read_text())[0])


def test_ast_round_trip():
    for name in ("program1", "program2", "good_triage"):
        p = program(name)
        tree, diags = check(p.to_source())
        assert diags == [], (name, diags)
        assert ast.from_tree(tree) == p


def test_ast_schema_builds():
    schema = ast.Program.model_json_schema()
    assert {"types", "steps", "workflows"} <= set(schema["properties"])


def test_nested_if_is_rejected():
    src = (EX / "program1.ppl").read_text().replace(
        "let res = escalate(ticket);", 'if analysis.urgency > 3 then { return ticket; }\n    let res = escalate(ticket);')
    try:
        ast.from_tree(parse(src)[0])
    except ast.ASTError:
        return
    raise AssertionError("nested if should raise ASTError")


def test_condition_b_verifies(tmp_path):
    good = program("program1").model_dump_json()
    sdk = FakeSDK([good, '{"types": []}'])
    c = GeminiClient(cache_dir=tmp_path / "c", token_log=tmp_path / "t.jsonl", sdk_client=sdk)
    r = generate_program_ast("triage tickets", c)
    assert r.verified and r.condition == "b" and r.tokens == 120
    bad = generate_program_ast("something else", c)          # JSON that misses fields
    assert not bad.verified and bad.attempts[0].diagnostics[0].error_code == "E_SCHEMA"


def test_viz_control_and_data_flow():
    dot = to_dot(program("program2"))
    assert dot.startswith('digraph "summarize_and_refine"')
    assert 'shape="diamond"' in dot and '[label="true"]' in dot and '[label="false"]' in dot
    assert dot.count("return ") == 2 and dot.rstrip().endswith("}")
    assert "retry 2 | 300 tok" in dot                      # step labels
    assert 'style="dashed"' in dot                          # data-flow edges


def test_viz_marks_bad_step_and_draws_trees():
    from ppl.viz import ast_dot, dot_for_source, parse_tree_dot
    dot = dot_for_source((EX / "invalid" / "type_mismatch.ppl").read_text())
    assert "#fde2e1" in dot
    tree = parse((EX / "program1.ppl").read_text())[0]
    assert "step_decl" in parse_tree_dot(tree) and "StepDecl" in ast_dot(ast.from_tree(tree))


INVALID = {"unknown_field": {"UNKNOWN_FIELD"}, "type_mismatch": {"TYPE_MISMATCH"},
           "bad_enum": {"INVALID_ENUM_VALUE"}, "undefined_names": {"UNDEFINED_STEP", "UNDEFINED_VARIABLE"},
           "bad_placeholder": {"E_UNKNOWN_PLACEHOLDER", "E_MISSING_RETURN"}}


def test_semantic_checks_catch_each_invalid_example():
    for name, codes in INVALID.items():
        _, diags = check((EX / "invalid" / f"{name}.ppl").read_text())
        found = {d.error_code for d in diags}
        assert codes <= found, (name, found)
        assert all(d.hint for d in diags), name             # every diagnostic carries a repair hint


def test_workflow_programs_verify():
    spec = json.loads((ROOT / "benchmark" / "workflow_inputs.json").read_text())
    for name, w in spec.items():
        assert check((ROOT / w["program"]).read_text())[1] == [], name
        assert len(w["inputs"]) == 20, name


def test_eval_fake_run(tmp_path):
    out = tmp_path / "results"
    subprocess.run([sys.executable, str(ROOT / "eval.py"), "--fake", "--run", "--only", "cl",
                    "--out", str(out)], check=True, capture_output=True, cwd=ROOT)
    rows = list(csv.DictReader((out / "eval.csv").open()))
    assert len(rows) == 21 and {r["condition"] for r in rows} == {"a", "b", "c"}
    assert all(r["verified"] == "True" for r in rows if r["condition"] in "bc")
    wf = list(csv.DictReader((out / "workflows.csv").open()))
    assert len(wf) == 60
    md = (out / "tables.md").read_text()
    assert "FAKE RUN" in md and "Table 6" in md


def test_benchmark_file_is_valid():
    items = json.loads((ROOT / "benchmark" / "prompts.json").read_text())
    assert 30 <= len(items) <= 40 and len({i["id"] for i in items}) == len(items)
    adv = [i for i in items if i["kind"] == "adversarial"]
    assert 0.3 <= len(adv) / len(items) <= 0.45                # spec: about 60% valid / 40% adversarial
    for i in items:
        assert {"id", "workflow", "kind", "request", "input"} <= set(i)
        assert i["workflow"] in {"extraction", "classification", "summarize_critique"}
        assert i["kind"] == "valid" or i["expect_error"]
