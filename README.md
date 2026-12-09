# PromptGate

A typed workflow language for multi-step LLM pipelines (CS415 Final Project, Track 6: Prompt and
Pipeline Language). Team 7: Caleb Kaalund and Mariama Barry.

Gemini proposes a PromptGate program, and PromptGate verifies it before a single step runs: the
grammar rejects malformed programs, the analyzer rejects type, scope and data-flow errors, and the
budget checks reject pipelines that could blow the retry or token budget. Failures go back to Gemini
as structured diagnostics (max 3 retries). Verified programs run step by step on Gemini with
structured JSON output.

## How each piece maps to the rubric

| Rubric item | Where |
|---|---|
| Static analysis and semantic verification | `analyzer.py` (types, scopes, fields, enums, calls, caps) + `frontend.budget_checks` (pipeline token budget) + `frontend.pipeline_checks` (prompt placeholders, missing returns) |
| Structured diagnostics (phase, error_code, message, hint) | `diagnostics.Diagnostic`, hints added in `frontend.HINTS` |
| Condition (a), free-text DSL | `repair.generate_program(..., repair=False)` |
| Condition (b), response_schema AST | `repair.generate_program_ast(request)` with `ast.Program` |
| Condition (c), repair loop, max 3 | `repair.generate_program(..., repair=True)` |
| Disk cache keyed by prompt + model + schema | `llm.GeminiClient.cache_key` |
| Token logging | `logs/tokens.jsonl` |
| Execution of verified programs | `executor.Runner` |
| Graphviz DAG | `viz.py` |
| Evaluation and ablation | `eval.py`, `benchmark/` |

## Final delivery (12/9)

### Run it

```bash
pip install -r requirements.txt            # plus Graphviz for PNGs: brew install graphviz
python -m pytest -q tests                  # 20 offline tests, no credentials needed

# check / draw a program
python demo.py --file examples/program1.ppl
python demo.py --file examples/invalid/type_mismatch.ppl
python -m ppl.viz examples/program2.ppl --out docs/figures   # flowchart, parse tree, AST (.dot + .png)

# evaluation (set credentials in your terminal only, never in a file)
export GEMINI_API_KEY=...                  # or: export GOOGLE_CLOUD_PROJECT=<id> after gcloud auth
python eval.py --fake                      # plumbing check with a scripted fake Gemini
python eval.py --run                       # real run: 36 prompts x 3 conditions + 3 workflows x 20 inputs
```

Outputs land in `results/` (`eval.csv`, `workflows.csv`, `tables.md`). Every Gemini response is cached
in `cache/` and every call is logged to `logs/tokens.jsonl`, so a rerun is free.

### What is where

| File | What it does |
|---|---|
| `grammar.lark` | EBNF grammar (Mariama), parsed with Lark's Earley parser |
| `analyzer.py` | Semantic analyzer (Mariama): types, scopes, fields, enums, step calls, retry/token caps |
| `ppl/frontend.py` | parse + analyzer + pipeline budget and data-flow checks, structured diagnostics with hints |
| `ppl/ast.py` | Canonical AST (Pydantic), `from_tree()` and `to_source()`; the response_schema for condition (b) |
| `ppl/llm.py` | google-genai client, disk cache, token log |
| `ppl/repair.py` | conditions (a), (b), (c); repair loop capped at 3 retries |
| `ppl/executor.py` | runs a verified workflow on Gemini with structured output and per-step retries |
| `ppl/viz.py` | Graphviz: workflow flowchart (control + data flow), parse tree, AST |
| `benchmark/prompts.json` | 36 requests, 22 valid / 14 adversarial, each adversarial one names the error it tempts |
| `benchmark/workflow_inputs.json` | 20 inputs each for the extraction, classification and summarize-and-critique workflows |
| `examples/invalid/` | one hand-written program per semantic error class |
| `eval.py` | runs everything above and writes the report tables |

### Known limits

- The Canonical AST caps nesting at one level (no `if` inside an `if`, no `and`/`or` in conditions),
  because Gemini's response_schema handles recursive models poorly. Condition (b) can only express that subset.
- Runtime values are checked against the declared output type, but a step's prompt quality is not checked.

##12/01 Demo for Environment Check
Access Here: https://drive.google.com/file/d/1l91_d1tSJs5L6gR6nWFGoPXLU0Mm24WU/view?usp=sharing

## AI disclosure

Caleb's side of this code was drafted with Claude (Anthropic) and reviewed, tested, and adapted by Caleb. 
