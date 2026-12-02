#This demo file is what was run during 12/01's progress check,it pointed to a standard API key rather than Vercel which the original demo.py asked for in order to function
"""Demo / CLI for the Gemini side.

  python demo.py "Summarize a support email and escalate it if the customer is upset" \
      --repair --run --doc "Your app deleted my files and nobody answered my emails."

  python demo.py --file examples/bad_budget.ppl      # check a hand-written program only

Every Gemini response is cached under cache/, so a second run is instant and free.
"""
import argparse
import json
import sys
from pathlib import Path

from ppl.frontend import check
from ppl.repair import generate_program
from ppl.executor import Runner, PipelineError


def show_diags(diags):
    for d in diags:
        print("  " + str(d).replace("\n", "\n  "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request", nargs="?", help="English request for Gemini")
    ap.add_argument("--file", help="check (and optionally run) a .ppl file instead of asking Gemini")
    ap.add_argument("--repair", action="store_true", help="Condition (c): feed errors back, max 3 retries")
    ap.add_argument("--run", action="store_true", help="execute the verified workflow")
    ap.add_argument("--doc", default="", help="text passed as the workflow's first input")
    ap.add_argument("--json", action="store_true", help="print the result summary as JSON")
    a = ap.parse_args()

    if a.file:
        program = Path(a.file).read_text()
        tree, diags = check(program)
        print("== program ==\n" + program)
        print("== verdict ==")
        print("  VERIFIED" if not diags else "  REJECTED")
        show_diags(diags)
        if diags or not a.run:
            sys.exit(0 if not diags else 1)
    else:
        if not a.request:
            ap.error("give a request or --file")
        res = generate_program(a.request, repair=a.repair)
        for i, att in enumerate(res.attempts):
            print(f"== attempt {i + 1}{' (cached)' if att.cached else ''}: "
                  f"{att.prompt_tokens}+{att.completion_tokens} tokens ==")
            print(att.program)
            print("  VERIFIED" if not att.diagnostics else "  REJECTED")
            show_diags(att.diagnostics)
        if a.json:
            print(json.dumps(res.summary(), indent=1))
        if not res.verified:
            sys.exit(1)
        tree = res.tree

    if a.run:
        print("== running ==")
        runner = Runner(tree)
        first = next((c for d in tree.children if getattr(d, "data", "") == "workflow_decl"
                      for c in d.children[1:2] if getattr(c, "data", "") == "param"), None)
        inputs = {str(first.children[0]): a.doc} if first is not None else {}
        try:
            out = runner.run(inputs=inputs)
            print("== output ==\n" + json.dumps(out, indent=1))
        except PipelineError as e:
            print("== runtime error ==")
            show_diags([e.diagnostic])
            sys.exit(1)


if __name__ == "__main__":
    main()
