"""Tests for evaluation module — answer extraction, scoring, symbolic equivalence."""
import pytest
from math_autoresearch.evaluation import (
    AnswerScore,
    _extract_last_boxed,
    _extract_last_math_span,
    aggregate_scores,
    extract_answer,
    has_python_block,
    has_tagged_thinking,
    is_symbolically_equivalent,
    normalize_answer,
    score_response,
)


# ---------------------------------------------------------------------------
# _extract_last_boxed
# ---------------------------------------------------------------------------

class TestExtractLastBoxed:
    def test_simple(self):
        assert _extract_last_boxed(r"Answer is \boxed{42}") == "42"

    def test_nested_braces(self):
        assert _extract_last_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"

    def test_multiple_boxed_takes_last(self):
        text = r"\boxed{1} some text \boxed{99}"
        assert _extract_last_boxed(text) == "99"

    def test_no_boxed(self):
        assert _extract_last_boxed("no answer here") is None

    def test_empty_boxed(self):
        assert _extract_last_boxed(r"\boxed{}") is None

    def test_deep_nesting(self):
        assert _extract_last_boxed(r"\boxed{a{b{c}}}") == "a{b{c}}"


# ---------------------------------------------------------------------------
# _extract_last_math_span
# ---------------------------------------------------------------------------

class TestExtractLastMathSpan:
    def test_dollar_math(self):
        assert _extract_last_math_span("result is $x^2$") == "x^2"

    def test_numeric_fallback(self):
        assert _extract_last_math_span("the value is 3.14") == "3.14"

    def test_fraction_fallback(self):
        assert _extract_last_math_span("answer: 1/2") == "1/2"

    def test_no_answer(self):
        assert _extract_last_math_span("no numbers here!") is None


# ---------------------------------------------------------------------------
# extract_answer
# ---------------------------------------------------------------------------

class TestExtractAnswer:
    def test_boxed_preferred(self):
        assert extract_answer(r"blah \boxed{7} done") == "7"

    def test_dollar_fallback(self):
        assert extract_answer("answer $42$") == "42"

    def test_plain_text_fallback(self):
        assert extract_answer("hello world") == "hello world"


# ---------------------------------------------------------------------------
# normalize_answer
# ---------------------------------------------------------------------------

class TestNormalizeAnswer:
    def test_strips_whitespace(self):
        assert normalize_answer("  42  ") == "42"

    def test_removes_commas(self):
        assert normalize_answer("1,000") == "1000"

    def test_removes_left_right(self):
        assert normalize_answer(r"\left(\right)") == "()"

    def test_removes_trailing_dot(self):
        assert normalize_answer("42.") == "42"

    def test_removes_dollar(self):
        assert normalize_answer("$42$") == "42"

    def test_collapses_whitespace(self):
        assert normalize_answer("a  b\nc") == "abc"


# ---------------------------------------------------------------------------
# is_symbolically_equivalent
# ---------------------------------------------------------------------------

class TestSymbolicEquivalence:
    def test_equal_numbers(self):
        assert is_symbolically_equivalent("42", "42") is True

    def test_fraction_decimal(self):
        assert is_symbolically_equivalent("0.5", "1/2") is True

    def test_not_equal(self):
        assert is_symbolically_equivalent("3", "4") is False

    def test_empty_strings(self):
        assert is_symbolically_equivalent("", "42") is False

    def test_latex_fraction_via_boxed(self):
        # In practice, LaTeX answers come through extract_answer/boxed extraction
        # Test the end-to-end path via score_response
        from math_autoresearch.evaluation import score_response
        r = score_response(r"\boxed{\frac{1}{2}}", r"\boxed{0.5}")
        assert r.symbolic_equivalence is True

    def test_plain_fraction(self):
        assert is_symbolically_equivalent("1/2", "0.5") is True

    def test_same_after_normalize(self):
        assert is_symbolically_equivalent(" 42 ", "42") is True


# ---------------------------------------------------------------------------
# has_tagged_thinking / has_python_block
# ---------------------------------------------------------------------------

class TestFormatDetection:
    def test_think_tags(self):
        assert has_tagged_thinking("<think>step1</think> answer") is True
        assert has_tagged_thinking("no tags here") is False
        assert has_tagged_thinking("<think>only open") is False

    def test_python_block(self):
        assert has_python_block("```python\nprint(1)\n```") is True
        assert has_python_block("no code") is False


# ---------------------------------------------------------------------------
# score_response
# ---------------------------------------------------------------------------

class TestScoreResponse:
    def test_exact_match(self):
        r = score_response(r"The answer is \boxed{42}", r"\boxed{42}")
        assert r.boxed_exact is True
        assert r.symbolic_equivalence is True
        assert r.format_adherence is True

    def test_symbolic_match_not_exact(self):
        r = score_response(r"\boxed{0.5}", r"\boxed{1/2}")
        assert r.boxed_exact is False
        assert r.symbolic_equivalence is True

    def test_no_boxed_in_response(self):
        r = score_response("answer is 42", r"\boxed{42}")
        assert r.format_adherence is False

    def test_require_think(self):
        r = score_response(r"<think>ok</think>\boxed{1}", r"\boxed{1}", require_think=True)
        assert r.format_adherence is True
        r2 = score_response(r"\boxed{1}", r"\boxed{1}", require_think=True)
        assert r2.format_adherence is False

    def test_require_code(self):
        r = score_response("```python\nprint(1)\n```\n\\boxed{1}", r"\boxed{1}", require_code=True)
        assert r.format_adherence is True
        r2 = score_response(r"\boxed{1}", r"\boxed{1}", require_code=True)
        assert r2.format_adherence is False


# ---------------------------------------------------------------------------
# aggregate_scores
# ---------------------------------------------------------------------------

class TestAggregateScores:
    def test_empty(self):
        result = aggregate_scores([])
        assert result["boxed_exact"] == 0.0

    def test_perfect(self):
        scores = [
            AnswerScore("42", "42", True, True, True, False),
            AnswerScore("7", "7", True, True, True, False),
        ]
        result = aggregate_scores(scores)
        assert result["boxed_exact"] == 1.0
        assert result["symbolic_equivalence"] == 1.0

    def test_mixed(self):
        scores = [
            AnswerScore("42", "42", True, True, True, True),
            AnswerScore("0", "1", False, False, False, False),
        ]
        result = aggregate_scores(scores)
        assert result["boxed_exact"] == 0.5
        assert result["tool_exec_pass_rate"] == 0.5
