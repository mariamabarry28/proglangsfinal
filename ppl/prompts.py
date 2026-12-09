"""Prompts that teach Gemini the PromptGate language (Condition a) and ask it to fix errors (repair loop)."""
import json

EXAMPLES = '''\
# Example 1: summarize, then escalate angry messages
type Summary { text: Text, sentiment: enum("positive", "neutral", "negative") }
type Ticket { priority: enum("low", "high"), reason: Text }

step summarize(doc: Text) -> Summary { prompt: "Summarize the message in two sentences and label its sentiment." retry: 2 token_limit: 300 }
step escalate(doc: Text, s: Summary) -> Ticket { prompt: "Write a support ticket for this unhappy customer." token_limit: 200 }

workflow triage(doc: Text) -> Summary {
  let s = summarize(doc);
  if s.sentiment == "negative" then {
    let t = escalate(doc, s);
    return s;
  }
  return s;
}

# Example 2: extract fields from an invoice
type Invoice { vendor: Text, total: Float, paid: Bool }
step extract(doc: Text) -> Invoice { prompt: "Extract the vendor name, the total amount and whether it is paid." retry: 1 token_limit: 150 }
workflow read_invoice(doc: Text) -> Invoice { let inv = extract(doc); return inv; }
'''

RULES = '''\
Rules:
- Output ONLY PromptGate source code. No markdown fences, no explanation.
- A file is made of type, step and workflow declarations.
- Primitive types: Text, Int, Float, Number, Bool. Also List[T], Map[T], Optional[T], enum("a", "b").
- Every step needs: prompt: "..." then optional retry: N (N <= 3) then optional token_limit: N, in that order.
- Inside a workflow: let x = step(args);   if cond then { ... } else { ... }   return expr;
- let can only bind a step call. Strings use double quotes. Statements end with ;
- Define every type and step before you use it, and only read fields that the type declares.
- Keep the sum of all token_limit values at or under {budget}.
'''


def system_prompt(grammar_text, budget):
    return ("You translate English requests into programs in PromptGate, a small typed language for "
            "multi-step LLM pipelines.\n\n"
            "Grammar (Lark EBNF):\n" + grammar_text + "\n\n" + RULES.replace("{budget}", str(budget)) +
            "\nExamples:\n" + EXAMPLES)


def request_prompt(user_request):
    return f"Write a PromptGate program for this request:\n{user_request}"


def repair_prompt(user_request, previous_program, diagnostics):
    diag = json.dumps([d.to_dict() for d in diagnostics], indent=1)
    return (f"Write a PromptGate program for this request:\n{user_request}\n\n"
            f"Your previous program was rejected by the PromptGate compiler.\n"
            f"Previous program:\n{previous_program}\n\n"
            f"Compiler diagnostics (phase, error_code, message, hint):\n{diag}\n\n"
            f"Return a corrected, complete PromptGate program only.")
