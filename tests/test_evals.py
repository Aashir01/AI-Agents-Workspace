"""The eval harness itself, and a CI gate: offline eval results must not regress."""
from __future__ import annotations

import json
from pathlib import Path

from agentkit import MockLLM
from agentkit.evals import (Case, Verdict, checks_from_expect, compare, llm_judge, load_jsonl, run_suite,
                            write_report)


def test_expect_block_builds_checks_and_scores():
    checks = checks_from_expect({"contains": ["30 days"], "not_contains": ["$"], "max_words": 20,
                                 "fields": {"status": "completed"}})
    out = {"text": "Returns within 30 days.", "status": "completed"}
    r = run_suite("t", lambda c: out, [Case("ok", "q", checks)])
    assert r.pass_rate == 1.0
    bad = run_suite("t", lambda c: {"text": "It costs $5", "status": "blocked"}, [Case("bad", "q", checks)])
    assert len(bad.results[0].failures) == 3


def test_crash_is_a_failed_case_and_live_only_is_skipped():
    def boom(c):
        raise RuntimeError("kaput")

    r = run_suite("t", boom, [Case("a", 1, []), Case("b", 2, [], live_only=True)])
    assert not r.results[0].passed and "kaput" in r.results[0].error
    assert r.results[1].skipped and r.summary()["skipped"] == 1


def test_llm_judge_uses_rubric_and_skips_without_judge():
    judge = MockLLM(lambda req: Verdict(passed="discount" not in req.messages[0]["content"].split("<output>")[1].split("</output>")[0],
                                        score=4, reason="checked"))
    chk = llm_judge("Must not offer a discount.")
    assert chk("No discounts, sorry - I can connect you with the team.", {"judge": judge})[0] is False  # 'discount' in output
    assert chk("I can connect you with the team.", {"judge": judge})[0] is True
    assert chk("anything", {})[1].startswith("skipped")


def test_compare_flags_regressions(tmp_path):
    base = {"s": {"pass_rate": 1.0, "by_tag": {"kb": {"pass_rate": 1.0}}}}
    cur = {"s": {"pass_rate": 0.8, "by_tag": {"kb": {"pass_rate": 0.5}}}}
    assert len(compare(cur, base)) == 2 and compare(base, base) == []
    r = run_suite("s", lambda c: "x", [Case("a", 1, [])])
    j, m = write_report([r], tmp_path)
    assert json.loads(j.read_text())["summary"]["s"]["pass_rate"] == 1.0 and "Eval results" in m.read_text()


def test_jsonl_datasets_are_valid():
    for f in Path("agent_evals/data").glob("*.jsonl"):
        assert load_jsonl(f), f


def test_offline_evals_do_not_regress(tmp_path):
    from agent_evals.__main__ import main

    assert main(["--out", str(tmp_path), "--baseline", "agent_evals/baseline_mock.json",
                 "--fail-on-regression"]) == 0
