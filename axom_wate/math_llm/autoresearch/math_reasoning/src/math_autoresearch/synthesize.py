"""Gemini synthetic-data scaffold with local Python verification."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass


@dataclass(frozen=True)
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str


def extract_python_blocks(text: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def build_teacher_request(problem: str, gold_answer: str) -> str:
    payload = {
        "instruction": (
            "Solve the problem with full mathematical reasoning inside <think> tags, include short "
            "verifiable Python if useful, and end with a final answer in \\boxed{} ."
        ),
        "problem": problem,
        "gold_answer": gold_answer,
        "requirements": [
            "Show all key derivation steps.",
            "If code is emitted, it must reproduce the final answer.",
            "Do not omit the final boxed answer.",
        ],
    }
    return json.dumps(payload, indent=2)


def run_python_safely(code: str, timeout_seconds: int = 5) -> SandboxResult:
    with tempfile.TemporaryDirectory(prefix="math_autoresearch_") as tmpdir:
        script_path = os.path.join(tmpdir, "verify.py")
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write(code)
        process = subprocess.run(
            [sys.executable, script_path],
            cwd=tmpdir,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        return SandboxResult(
            returncode=process.returncode,
            stdout=process.stdout,
            stderr=process.stderr,
        )


def verify_teacher_response(response_text: str, gold_answer: str) -> dict:
    code_blocks = extract_python_blocks(response_text)
    verification = {
        "has_code": bool(code_blocks),
        "executed": False,
        "matched_gold": False,
        "stdout": "",
        "stderr": "",
    }
    if not code_blocks:
        return verification

    result = run_python_safely(code_blocks[0])
    verification["executed"] = True
    verification["stdout"] = result.stdout
    verification["stderr"] = result.stderr
    verification["matched_gold"] = gold_answer.strip() in result.stdout
    return verification


def generate_with_gemini(problem: str, gold_answer: str, model: str = "gemini-2.5-flash") -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for synthetic generation")

    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("google-genai is not installed. Run `uv sync --extra judge`.") from exc

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=build_teacher_request(problem, gold_answer),
    )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Gemini returned an empty response")
    return text