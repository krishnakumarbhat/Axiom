"""Tests for the judge module — prompt building only (no Gemini calls)."""
import json
import pytest

from math_autoresearch.judge import JudgeRequest, build_judge_prompt, judge_with_gemini


class TestJudgeRequest:
    def test_creation(self):
        req = JudgeRequest(question="2+2", gold_answer="4", response="The answer is 4")
        assert req.question == "2+2"
        assert req.gold_answer == "4"


class TestBuildJudgePrompt:
    def test_is_valid_json(self):
        req = JudgeRequest(question="What is 2+2?", gold_answer="4", response="\\boxed{4}")
        prompt = build_judge_prompt(req)
        parsed = json.loads(prompt)
        assert parsed["task"] == "grade_math_reasoning"
        assert "criteria" in parsed
        assert "correctness" in parsed["criteria"]

    def test_contains_fields(self):
        req = JudgeRequest(question="q", gold_answer="a", response="r")
        prompt = build_judge_prompt(req)
        parsed = json.loads(prompt)
        assert parsed["question"] == "q"
        assert parsed["gold_answer"] == "a"
        assert parsed["response"] == "r"
        assert "output_schema" in parsed


class TestJudgeWithGemini:
    def test_no_api_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        req = JudgeRequest(question="q", gold_answer="a", response="r")
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            judge_with_gemini(req)
