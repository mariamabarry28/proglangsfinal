# PPL: Gemini side (Caleb)

This is the Gemini half of the Prompt & Pipeline Language project. It covers calling Gemini on
Vertex AI, caching every response to disk, logging tokens, the repair loop (max 3 retries),
and running a verified workflow one step at a time.

## Where it goes in the repo

These files sit at the root of `proglangsfinal`, next to Mariama's `grammar.lark`.

```
proglangsfinal/
  grammar.lark           (Mariama)
  testfiles.py           (Mariama)
  analyzer.py            (Mariama, when ready: analyze(tree) -> list of diagnostics)
  ppl/
    config.py            settings (model, project, budget)
    llm.py               Gemini client + disk cache + token log
    prompts.py           system prompt, examples, repair prompt
    frontend.py          parse with grammar.lark, call Mariama's analyzer, budget checks
    repair.py            Condition (a), repair loop (c), hook for Condition (b)
    executor.py          runs a verified workflow against Gemini
    diagnostics.py       phase / error_code / message / hint
  demo.py
  examples/*.ppl
```

## One-time setup (about 15 minutes)

1. In the Google Cloud console, pick the project with the class credits and enable **Vertex AI API**.
2. Install the gcloud CLI, then run `gcloud auth application-default login`.
3. Run `pip install google-genai lark pydantic pytest`.
4. Run `export GOOGLE_CLOUD_PROJECT=<your-project-id>`.
5. Check the current Flash model ID in the Vertex docs. If it isn't `gemini-2.5-flash`, run
   `export PPL_MODEL=<model-id>`.
6. Run `python -m pytest -q tests/test_gemini_side.py`. All 8 tests use a fake Gemini, so they
   pass with no credentials.

## Demo script for Tuesday

Run each command once the night before so the answers are cached. On stage they then run
instantly and don't depend on Wi-Fi or quota.

```bash
# 1. A hand-written program that passes
python demo.py --file examples/good_triage.ppl

# 2. Rejected programs, with structured diagnostics
python demo.py --file examples/bad_budget.ppl     # E_RETRY_CAP + E_TOKEN_BUDGET
python demo.py --file examples/bad_syntax.ppl     # E_SYNTAX with line, column, hint

# 3. End to end: English to Gemini to PPL to verify to run
python demo.py "Summarize a customer support email and, if the customer is upset, write an escalation ticket" \
  --repair --run --doc "Your update deleted all my files and nobody has answered my emails for a week."
```

What to point at while it runs:
- the generated program, and VERIFIED or REJECTED with error codes;
- the token counts on each attempt, plus `[cache]` on the second run;
- `logs/tokens.jsonl` (one line per call) and `cache/` (one JSON per response);
- each step returning the shape its type declares, because the step's type becomes Gemini's response schema.

## How each piece maps to the rubric

| Rubric item | Where |
|---|---|
| Condition (a), free-text DSL | `repair.generate_program(..., repair=False)` |
| Condition (b), response_schema AST | `repair.generate_ast_json(request, ast_model)` (needs Mariama's Pydantic root model) |
| Condition (c), repair loop, max 3 | `repair.generate_program(..., repair=True)` |
| Disk cache keyed by prompt + model + schema | `llm.GeminiClient.cache_key` |
| Token logging | `logs/tokens.jsonl` |
| Structured diagnostics | `diagnostics.Diagnostic` |
| Execution of verified programs | `executor.Runner` |
| Eval hook | `GenerationResult.summary()` returns verified, retries, tokens, syntax_ok_first_try |

## Still to do after the demo

- Plug in Mariama's analyzer (`frontend.mariama_analyzer`) and her Pydantic AST (Condition b).
- Benchmark: 30 to 40 requests in a JSON file. Loop over `generate_program` for (a) and (c),
  and over `generate_ast_json` for (b), and write each `summary()` to a CSV for the tables.
- Grammar issues for Mariama:
  - `List[Text]`, `Optional[Text]` and `Map[Text]` parse the same as `Text`.
  - `not x == "a"` parses the same as `x == "a"`, so the `not` is silently dropped.
  - Both need named alternatives in `grammar.lark` (for example `-> list_type`, `-> not_op`).

## AI disclosure

This code was drafted with Claude (Anthropic) and reviewed, tested, and adapted by Caleb. List it
in the report's AI-Tool Usage Disclosure, which the course requires.
