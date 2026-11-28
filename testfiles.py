#Mariama Barry, 11/27
#Test Cases for Final Drafted Grammar

# test_grammar.py
# Tests for the PPL grammar stored in grammar.ppl.
# These tests only check syntax: does a program parse or not?
# Meaning checks, such as undefined names, type mismatches, or the
# retry cap, are handled later by the semantic analyzer.

import pytest
from lark import Lark
from lark.exceptions import LarkError

# Load the grammar file and build the parser once for all tests.
with open("grammar.ppl") as f:
    parser = Lark(f.read(), parser="earley")

# Programs that should parse successfully with Grammar.ppl
GOOD = [
    # Type declarations: one field, several fields, a trailing comma,
    # and each kind of container type.
    'type A { x: Text }',
    'type A { x: Text, y: Int }',
    'type A { x: Text, y: Int, }',
    'type A { items: List[Text] }',
    'type A { lookup: Map[Int] }',
    'type A { note: Optional[Text] }',
    'type A { mood: enum("good", "bad") }',
    'type A { nested: List[Map[Text]] }',

    # Step declarations: with and without parameters, and with the
    # optional retry and token_limit settings in the body.
    'step ask() -> Text { prompt: "hi" }',
    'step ask(doc: Text) -> Text { prompt: "hi" }',
    'step ask(a: Text, b: Int) -> Text { prompt: "hi" }',
    'step ask(doc: Text) -> Text { prompt: "hi" retry: 2 }',
    'step ask(doc: Text) -> Text { prompt: "hi" token_limit: 500 }',
    'step ask(doc: Text) -> Text { prompt: "hi" retry: 2 token_limit: 500 }',

    # Workflow declarations: returning a value, calling a step,
    # and reading fields from a result.
    'workflow w(doc: Text) -> Text { return doc; }',
    'workflow w(doc: Text) -> Text { let r = ask(doc); return r; }',
    'workflow w(doc: Text) -> Text { let r = ask(doc); return r.text; }',
    'workflow w(doc: Text) -> Text { let r = ask(doc); return r.a.b; }',

    # If statements: with and without an else branch.
    'workflow w(doc: Text) -> Text { let r = ask(doc); if r.ok == "yes" then { return r; } return doc; }',
    'workflow w(doc: Text) -> Text { let r = ask(doc); if r.ok == "yes" then { return r; } else { return doc; } }',
    'workflow w(doc: Text) -> Text { let r = ask(doc); if r.n > 3 then { return r; } return doc; }',

    # Conditions using and, or, not, and parentheses.
    'workflow w(doc: Text) -> Text { let r = ask(doc); if r.a == "x" and r.b != "y" then { return r; } return doc; }',
    'workflow w(doc: Text) -> Text { let r = ask(doc); if r.a == "x" or r.b == "y" then { return r; } return doc; }',
    'workflow w(doc: Text) -> Text { let r = ask(doc); if not r.a == "x" then { return r; } return doc; }',
    'workflow w(doc: Text) -> Text { let r = ask(doc); if (r.a == "x") then { return r; } return doc; }',

    # Comments, on their own line and after code.
    '# a comment\ntype A { x: Text }',
    'type A { x: Text } # trailing comment',

    # A file with a type, a step, and a workflow together.
    'type A { x: Text }\nstep ask(d: Text) -> A { prompt: "hi" }\nworkflow w(d: Text) -> A { let r = ask(d); return r; }',
]


@pytest.mark.parametrize("program", GOOD)
def test_good_programs_parse(program):
    # If the program does not parse, Lark raises an error and the test fails.
    parser.parse(program)


# Programs that should be rejected by the parser.

BAD = [
    # Type declarations: no fields, missing brace, missing colon, missing name.
    'type A { }',
    'type A { x: Text',
    'type A { x Text }',
    'type { x: Text }',

    # Step declarations: missing arrow, missing prompt, settings in the
    # wrong order, a non-numeric retry, and an unterminated string.
    'step ask(d: Text) Text { prompt: "hi" }',
    'step ask(d: Text) -> Text { }',
    'step ask(d: Text) -> Text { retry: 2 }',
    'step ask(d: Text) -> Text { retry: 2 prompt: "hi" }',
    'step ask(d: Text) -> Text { prompt: "hi" token_limit: 5 retry: 2 }',
    'step ask(d: Text) -> Text { prompt: "hi" retry: two }',
    'step ask(d: Text) -> Text { prompt: "hi }',

    # Workflow declarations: empty body, missing semicolon, let without a
    # step call, if without then, and a missing return type.
    'workflow w(d: Text) -> Text { }',
    'workflow w(d: Text) -> Text { let r = ask(d) return r; }',
    'workflow w(d: Text) -> Text { let r = 5; return r; }',
    'workflow w(d: Text) -> Text { if d == "a" { return d; } }',
    'workflow w(d: Text) { return d; }',

    # Whole file: an empty file, and a statement outside any workflow.
    '',
    'let r = ask(d);',
]


@pytest.mark.parametrize("program", BAD)
def test_bad_programs_fail(program):
    # The parser should raise an error for every program in this list.
    with pytest.raises(LarkError):
        parser.parse(program)
