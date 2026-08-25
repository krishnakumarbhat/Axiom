"""Tests for the synthesize module — sandbox and request building (no Gemini)."""
import pytest

from math_autoresearch.synthesize import (
    build_teacher_request,
    extract_python_blocks,
    run_python_safely,
    verify_teacher_response,
)


class TestExtractPythonBlocks:
    def test_single_block(self):
        text = "before\n```python\nprint(42)\n```\nafter"
        blocks = extract_python_blocks(text)
        assert len(blocks) == 1
        assert "print(42)" in blocks[0]

    def test_multiple_blocks(self):
        text = "```python\na = 1\n```\n```python\nb = 2\n```"
        blocks = extract_python_blocks(text)
        assert len(blocks) == 2

    def test_no_blocks(self):
        assert extract_python_blocks("no code here") == []


class TestBuildTeacherRequest:
    def test_contains_problem(self):
        req = build_teacher_request("What is 2+2?", "4")
        assert "2+2" in req
        assert "4" in req

    def test_is_json(self):
        import json
        req = build_teacher_request("x", "y")
        parsed = json.loads(req)
        assert "instruction" in parsed
        assert "requirements" in parsed


class TestRunPythonSafely:
    def test_simple_print(self):
        result = run_python_safely("print(42)")
        assert result.returncode == 0
        assert "42" in result.stdout

    def test_error_code(self):
        result = run_python_safely("raise ValueError('boom')")
        assert result.returncode != 0
        assert "boom" in result.stderr

    def test_timeout(self):
        with pytest.raises(Exception):
            # This should timeout or raise
            run_python_safely("import time; time.sleep(30)", timeout_seconds=1)


class TestVerifyTeacherResponse:
    def test_with_matching_code(self):
        response = "The answer is 42.\n```python\nprint(42)\n```"
        result = verify_teacher_response(response, "42")
        assert result["has_code"] is True
        assert result["executed"] is True
        assert result["matched_gold"] is True

    def test_with_wrong_code(self):
        response = "```python\nprint(99)\n```"
        result = verify_teacher_response(response, "42")
        assert result["executed"] is True
        assert result["matched_gold"] is False

    def test_no_code(self):
        response = "The answer is 42."
        result = verify_teacher_response(response, "42")
        assert result["has_code"] is False
        assert result["executed"] is False
