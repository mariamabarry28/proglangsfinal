"""Offline tests: a fake Gemini stands in for Vertex AI, so these run with no credentials."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
if not any((HERE.parent / g).exists() for g in ("grammar.lark", "grammar.ppl")):
    os.environ.setdefault("PPL_GRAMMAR", str(HERE / "grammar_copy.ppl"))

from ppl import config  # noqa: E402
from ppl.frontend import check  # noqa: E402
from ppl.llm import GeminiClient  # noqa: E402
from ppl.repair import generate_program  # noqa: E402
from ppl.executor import Runner  # noqa: E402

GOOD = (HERE.parent / "examples" / "good_triage.ppl").read_text()


class FakeResp:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = type("U", (), {"prompt_token_count": 100, "candidates_token_count": 20})()


class FakeSDK:
    """Returns queued answers in order and records every call."""
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append(contents)
        return FakeResp(self.answers.pop(0))


def client(tmp_path, answers):
    sdk = FakeSDK(answers)
    return GeminiClient(cache_dir=tmp_path / "cache", token_log=tmp_path / "tokens.jsonl", sdk_client=sdk), sdk


def test_cache_and_token_log(tmp_path):
    c, sdk = client(tmp_path, ["hello"])
    r1 = c.generate("hi", tag="t")
    r2 = c.generate("hi", tag="t")
    assert r1.text == r2.text == "hello"
    assert not r1.cached and r2.cached and len(sdk.calls) == 1
    rows = [json.loads(l) for l in (tmp_path / "tokens.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["prompt_tokens"] == 100


def test_good_program_verifies():
    tree, diags = check(GOOD)
    assert tree is not None and diags == []


def test_budget_and_retry_rejected():
    _, diags = check((HERE.parent / "examples" / "bad_budget.ppl").read_text())
    codes = {d.error_code for d in diags}
    assert "E_TOKEN_BUDGET" in codes
    assert codes & {"E_RETRY_CAP", "RETRY_LIMIT_EXCEEDED"}   # ours, or Mariama's analyzer (same check)


def test_syntax_error_is_structured():
    _, diags = check((HERE.parent / "examples" / "bad_syntax.ppl").read_text())
    assert diags[0].phase == "syntax" and diags[0].error_code == "E_SYNTAX" and diags[0].line == 1


def test_repair_loop_recovers(tmp_path):
    bad = "step s(d: Text) -> Text { prompt: \"x\" retry: 9 }\nworkflow w(d: Text) -> Text { let r = s(d); return r; }"
    c, sdk = client(tmp_path, ["```\n" + bad + "\n```", GOOD])
    res = generate_program("triage emails", client=c, repair=True)
    assert res.verified and res.retries == 1
    assert "RETRY_LIMIT_EXCEEDED" in sdk.calls[1] or "E_RETRY_CAP" in sdk.calls[1]   # fed back to Gemini
    assert "hint" in sdk.calls[1]


def test_no_repair_stops_after_one(tmp_path):
    c, _ = client(tmp_path, ["not ppl at all"])
    res = generate_program("x", client=c, repair=False)
    assert not res.verified and len(res.attempts) == 1


def test_runner_branches(tmp_path):
    tree, _ = check(GOOD)
    c, sdk = client(tmp_path, [json.dumps({"text": "Angry user.", "sentiment": "negative"}),
                               json.dumps({"priority": "high", "reason": "data loss"})])
    out = Runner(tree, client=c, log=lambda *_: None).run(inputs={"doc": "You deleted my files!"})
    assert out["sentiment"] == "negative" and len(sdk.calls) == 2   # escalate ran


def test_runner_step_retry(tmp_path):
    tree, _ = check(GOOD)
    c, sdk = client(tmp_path, ["{oops", json.dumps({"text": "Fine.", "sentiment": "positive"})])
    out = Runner(tree, client=c, log=lambda *_: None).run(inputs={"doc": "Thanks!"})
    assert out["sentiment"] == "positive" and len(sdk.calls) == 2


def test_grammar_keeps_list_optional_map_and_not():
    src = ('type E { a: List[Text], b: Optional[Int], c: Map[Float], d: Number }\n'
           'step s(x: Text) -> E { prompt: "p" }\n'
           'workflow w(x: Text) -> E { let r = s(x); if not r.d == 1 then { return r; } return r; }')
    tree, diags = check(src)
    assert diags == []
    kinds = {t.data for t in tree.iter_subtrees()}
    assert {"list_type", "optional_type", "map_type", "not_op"} <= kinds


def test_not_flips_branch(tmp_path):
    src = ('type R { mood: Text }\nstep s(x: Text) -> R { prompt: "p" }\n'
           'step t(x: Text) -> R { prompt: "q" }\n'
           'workflow w(x: Text) -> R { let r = s(x); if not r.mood == "ok" then { let u = t(x); return u; } return r; }')
    tree, _ = check(src)
    c, sdk = client(tmp_path, [json.dumps({"mood": "ok"})])
    Runner(tree, client=c, log=lambda *_: None).run(inputs={"x": "hi"})
    assert len(sdk.calls) == 1        # mood is "ok", so `not` skips the branch
