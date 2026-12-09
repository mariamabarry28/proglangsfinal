"""Evaluation harness for the final report (Track 6: Prompt and Pipeline Language).

Part 1, generation benchmark (benchmark/prompts.json, 36 prompts, 22 valid / 14 adversarial).
Every prompt runs under three conditions:
  a  Gemini writes PromptGate text, checked once (no repair)
  b  Gemini fills the Canonical AST (ppl/ast.py) through response_schema, printed back to text, checked
  c  condition (a) + repair loop: diagnostics go back to Gemini, max 3 retries
Metrics: syntax pass rate, semantic catch rate on adversarial prompts, verified rate, end-to-end
task accuracy (valid prompts that verify AND run to completion, with --run), repair convergence
(how many retries it took), and token usage.

Part 2, workflow runs (benchmark/workflow_inputs.json). The three Track 6 workflows
(extraction, classification, summarize-and-critique) each run on 20 inputs. Metrics: step output
schema validity on the first try, retry recovery rate, and token overhead from retries.

  python eval.py --fake                  # offline, scripted fake Gemini, checks the plumbing (no credits)
  python eval.py --run                   # real Vertex AI run: generation benchmark + execute verified programs
  python eval.py --part workflows        # only part 2
  python eval.py --only ad               # only prompt ids starting with "ad"

Outputs: results/eval.csv, results/workflows.csv and results/tables.md.
All Gemini calls are cached on disk, so re-running after a crash only pays for new calls.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from ppl.executor import PipelineError, Runner
from ppl.frontend import check
from ppl.llm import GeminiClient
from ppl.repair import generate_program, generate_program_ast

ROOT = Path(__file__).resolve().parent
CONDITIONS = ["a", "b", "c"]
WORKFLOWS = ["extraction", "classification", "summarize_critique"]
GEN_COLUMNS = ["id", "workflow", "kind", "condition", "verified", "syntax_ok_first_try", "retries",
               "tokens", "expect", "first_errors", "final_errors", "caught", "ran", "run_ok", "step_calls",
               "step_schema_ok_first", "run_error"]
WF_COLUMNS = ["workflow", "input_no", "run_ok", "run_error", "step_calls", "first_try_ok",
              "recovered", "failed", "tokens", "first_try_tokens"]


def first_param(tree):
    wf = next(d for d in tree.children if getattr(d, "data", "") == "workflow_decl")
    return [str(c.children[0]) for c in wf.children[1:] if getattr(c, "data", "") == "param"]


def run_tree(tree, client, text):
    """Execute a verified program on one input. Returns (ok, error_code, runner)."""
    runner = Runner(tree, client, log=lambda *a, **k: None)
    try:
        runner.run(inputs={p: text for p in first_param(tree)})
        return True, "", runner
    except PipelineError as e:
        return False, e.diagnostic.error_code, runner


# -- part 1: one prompt, one condition ----------------------------------------------------
def run_one(item, condition, client, execute):
    if condition == "b":
        res = generate_program_ast(item["request"], client)
    else:
        res = generate_program(item["request"], client, repair=(condition == "c"))
    s = res.summary()
    first = [d.error_code for d in res.attempts[0].diagnostics]
    last = [d.error_code for d in res.attempts[-1].diagnostics]
    expect = set(item.get("expect_error", []))
    row = {"id": item["id"], "workflow": item["workflow"], "kind": item.get("kind", "valid"),
           "condition": condition, "verified": s["verified"],
           "syntax_ok_first_try": s["syntax_ok_first_try"], "retries": s["retries"], "tokens": s["tokens"],
           "expect": " ".join(sorted(expect)), "first_errors": " ".join(first), "final_errors": " ".join(last),
           # an adversarial prompt is "caught" when the checker reports one of the errors it tempts
           "caught": bool(expect & set(first)) if expect else "",
           "ran": False, "run_ok": "", "step_calls": "", "step_schema_ok_first": "", "run_error": ""}
    if execute and res.verified:
        ok, err, runner = run_tree(res.tree, client, item.get("input", ""))
        firsts = [t for t in runner.trace if t["attempt"] == 0]
        row.update(ran=True, run_ok=ok, run_error=err, step_calls=len(firsts),
                   step_schema_ok_first=sum(t["ok"] for t in firsts))
    return row


# -- part 2: one workflow, one input ------------------------------------------------------
def run_workflow_input(name, tree, client, i, text):
    ok, err, runner = run_tree(tree, client, text)
    calls = []
    for t in runner.trace:                         # group attempts into calls (attempt 0 starts a call)
        if t["attempt"] == 0:
            calls.append([])
        calls[-1].append(t)
    first_ok = sum(c[0]["ok"] for c in calls)
    recovered = sum((not c[0]["ok"]) and c[-1]["ok"] for c in calls)
    return {"workflow": name, "input_no": i, "run_ok": ok, "run_error": err, "step_calls": len(calls),
            "first_try_ok": first_ok, "recovered": recovered, "failed": len(calls) - first_ok - recovered,
            "tokens": sum(t["tokens"] for t in runner.trace),
            "first_try_tokens": sum(c[0]["tokens"] for c in calls)}


# -- tables -------------------------------------------------------------------------------
def pct(xs):
    xs = list(xs)
    return f"{100 * sum(bool(x) for x in xs) / len(xs):.0f}%" if xs else "n/a"


def mean(xs):
    xs = list(xs)
    return f"{statistics.mean(xs):.1f}" if xs else "n/a"


def gen_tables(rows):
    out = []
    base = [r["tokens"] for r in rows if r["condition"] == "a"]
    n = len({r["id"] for r in rows})
    out += [f"## Table 1. Conditions (a), (b), (c) on the {n}-prompt benchmark", "",
            "| Condition | Syntax pass (1st try) | Semantic catch rate (adversarial) | Verified (valid prompts) "
            "| End-to-end task accuracy | Avg retries | Avg tokens | Token overhead vs (a) |",
            "|---|---|---|---|---|---|---|---|"]
    for c in CONDITIONS:
        rs = [r for r in rows if r["condition"] == c]
        if not rs:
            continue
        valid = [r for r in rs if r["kind"] == "valid"]
        adv = [r for r in rs if r["kind"] == "adversarial"]
        e2e = pct(r["verified"] and r["run_ok"] is True for r in valid) if any(r["ran"] for r in rs) else "needs --run"
        tok = [r["tokens"] for r in rs]
        over = f"{statistics.mean(tok) / statistics.mean(base):.2f}x" if base and statistics.mean(base) else "n/a"
        out.append(f"| ({c}) | {pct(r['syntax_ok_first_try'] for r in rs)} | {pct(r['caught'] for r in adv)} | "
                   f"{pct(r['verified'] for r in valid)} | {e2e} | {mean(r['retries'] for r in rs)} | "
                   f"{mean(tok)} | {over} |")

    out += ["", "## Table 2. Verified rate by workflow type (valid prompts)", "",
            "| Workflow | " + " | ".join(f"({c})" for c in CONDITIONS) + " |", "|---|" + "---|" * len(CONDITIONS)]
    for w in WORKFLOWS:
        cells = [pct(r["verified"] for r in rows if r["workflow"] == w and r["condition"] == c and r["kind"] == "valid")
                 for c in CONDITIONS]
        out.append(f"| {w} | " + " | ".join(cells) + " |")

    c_rows = [r for r in rows if r["condition"] == "c"]
    if c_rows:
        dist = {k: 0 for k in ("0 (first try)", "1", "2", "3", "not repaired")}
        for r in c_rows:
            key = "not repaired" if not r["verified"] else ("0 (first try)" if r["retries"] == 0 else str(r["retries"]))
            dist[key] += 1
        needed = [r for r in c_rows if r["retries"] > 0 or not r["verified"]]
        out += ["", "## Table 3. Repair convergence, condition (c)", "",
                "| Retries needed | Programs |", "|---|---|"] + [f"| {k} | {v} |" for k, v in dist.items()]
        out += ["", f"Programs that failed the first check: {len(needed)}. "
                f"Recovered by the repair loop: {pct(r['verified'] for r in needed)}."]

    adv = sorted({r["id"] for r in rows if r["kind"] == "adversarial"})
    if adv:
        out += ["", "## Table 4. Adversarial prompts", "",
                "| Prompt | Tempts | (a) 1st-try errors | (a) caught | (b) errors | (c) final verified |",
                "|---|---|---|---|---|---|"]
        for i in adv:
            by = {r["condition"]: r for r in rows if r["id"] == i}
            a, b, c = by.get("a", {}), by.get("b", {}), by.get("c", {})
            out.append(f"| {i} | {a.get('expect', '')} | {a.get('first_errors') or 'none'} | "
                       f"{'yes' if a.get('caught') else 'no'} | {b.get('first_errors') or 'none'} | "
                       f"{c.get('verified', '')} |")

    errs = {}
    for r in rows:
        for e in r["first_errors"].split():
            errs[e] = errs.get(e, 0) + 1
    out += ["", "## Table 5. First-attempt errors (all conditions)", "", "| Error code | Count |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in sorted(errs.items(), key=lambda kv: -kv[1])] or ["| none | 0 |"]
    return out


def wf_tables(rows):
    out = ["", "## Table 6. Workflow runs (20 inputs each)", "",
           "| Workflow | Runs completed | Step calls | Schema-valid 1st try | Retry recovery | Token overhead from retries |",
           "|---|---|---|---|---|---|"]
    for w in WORKFLOWS:
        rs = [r for r in rows if r["workflow"] == w]
        if not rs:
            continue
        calls = sum(r["step_calls"] for r in rs)
        first = sum(r["first_try_ok"] for r in rs)
        bad = calls - first
        rec = sum(r["recovered"] for r in rs)
        tok, tok1 = sum(r["tokens"] for r in rs), sum(r["first_try_tokens"] for r in rs)
        out.append(f"| {w} | {pct(r['run_ok'] for r in rs)} | {calls} | "
                   f"{f'{100 * first / calls:.0f}%' if calls else 'n/a'} | "
                   f"{f'{rec}/{bad}' if bad else 'no failures'} | "
                   f"{f'+{100 * (tok - tok1) / tok1:.1f}%' if tok1 else 'n/a'} |")
    return out


# -- fake Gemini for --fake ---------------------------------------------------------------
class FakeSDK:
    """Deterministic stand-in for Vertex AI. Some first attempts break on purpose, so the repair
    loop and the tables have something to show. The numbers are NOT results."""
    GOOD = (ROOT / "examples" / "program1.ppl").read_text()

    def __init__(self):
        self.models = self
        self.n = 0

    def generate_content(self, model, contents, config):
        self.n += 1
        schema = getattr(config, "response_schema", None)
        if schema is not None and hasattr(schema, "model_json_schema"):      # condition b
            from ppl.ast import from_tree
            from ppl.frontend import parse
            return _Resp(from_tree(parse(self.GOOD)[0]).model_dump_json())
        if schema is not None:                                               # a step with JSON output
            bad = self.n % 7 == 0                                            # sometimes the wrong shape
            return _Resp("{}" if bad else json.dumps(_sample(schema if isinstance(schema, dict) else {})))
        if contents.startswith("Write a PromptGate"):
            if "previous program" in contents.lower():
                return _Resp(self.GOOD)                                      # repair succeeds
            if len(contents) % 3 == 0:
                return _Resp(self.GOOD.replace("->", "=>", 1))               # syntax error
            if len(contents) % 3 == 1:
                return _Resp(self.GOOD.replace("retry: 2", "retry: 9", 1))   # retry over the cap
            return _Resp(self.GOOD)
        return _Resp("Thanks for reaching out, we're on it.")                # a Text step


class _Resp:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = type("U", (), {"prompt_token_count": 900, "candidates_token_count": 180})()


def _sample(s):
    t = (s.get("type") or "STRING").upper()
    if "enum" in s:
        return s["enum"][-1]
    if t == "OBJECT":
        return {k: _sample(v) for k, v in s.get("properties", {}).items()}
    if t == "ARRAY":
        return [_sample(s.get("items", {}))]
    return {"NUMBER": 3, "INTEGER": 3, "BOOLEAN": True}.get(t, "sample")


# -- main ---------------------------------------------------------------------------------
def write_csv(path, cols, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="offline fake Gemini (tests the pipeline only)")
    ap.add_argument("--run", action="store_true", help="also execute verified programs in part 1")
    ap.add_argument("--part", choices=["all", "generation", "workflows"], default="all")
    ap.add_argument("--only", default="", help="only prompt ids starting with this")
    ap.add_argument("--conditions", default="abc")
    ap.add_argument("--prompts", default=str(ROOT / "benchmark" / "prompts.json"))
    ap.add_argument("--inputs", default=str(ROOT / "benchmark" / "workflow_inputs.json"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.fake:
        client = GeminiClient(cache_dir=out / "fake_cache", token_log=out / "fake_tokens.jsonl", sdk_client=FakeSDK())
    else:
        client = GeminiClient()
    md = ["# PromptGate evaluation", ""]
    if a.fake:
        md = ["> FAKE RUN: numbers come from a scripted fake Gemini, not real results.", ""] + md

    if a.part in ("all", "generation"):
        items = [i for i in json.loads(Path(a.prompts).read_text()) if i["id"].startswith(a.only)]
        rows = []
        for item in items:
            for c in a.conditions:
                row = run_one(item, c, client, a.run)
                rows.append(row)
                print(f"{item['id']:5} ({c}) verified={row['verified']!s:5} retries={row['retries']} "
                      f"tokens={row['tokens']:5} first={row['first_errors'] or '-'}", file=sys.stderr)
        write_csv(out / "eval.csv", GEN_COLUMNS, rows)
        md += gen_tables(rows)

    if a.part in ("all", "workflows"):
        spec = json.loads(Path(a.inputs).read_text())
        wrows = []
        for name in WORKFLOWS:
            tree, diags = check((ROOT / spec[name]["program"]).read_text())
            if diags:
                sys.exit(f"{spec[name]['program']} does not verify: {diags[0]}")
            for i, text in enumerate(spec[name]["inputs"], 1):
                r = run_workflow_input(name, tree, client, i, text)
                wrows.append(r)
                print(f"{name:18} #{i:2} ok={r['run_ok']!s:5} calls={r['step_calls']} "
                      f"recovered={r['recovered']} tokens={r['tokens']}", file=sys.stderr)
        write_csv(out / "workflows.csv", WF_COLUMNS, wrows)
        md += wf_tables(wrows)

    text = "\n".join(md) + "\n"
    (out / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
