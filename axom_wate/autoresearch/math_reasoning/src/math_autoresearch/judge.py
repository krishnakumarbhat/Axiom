"""Optional Gemini-based math judge for ambiguous or non-deterministic cases."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class JudgeRequest:
    question: str
    gold_answer: str
    response: str


def build_judge_prompt(request: JudgeRequest) -> str:
    payload = {
        "task": "grade_math_reasoning",
        "criteria": ["correctness", "faithfulness", "coherence"],
        "question": request.question,
        "gold_answer": request.gold_answer,
        "response": request.response,
        "output_schema": {
            "correct": "boolean",
            "faithful": "boolean",
            "coherent": "boolean",
            "score": "float_0_to_1",
            "rationale": "string",
        },
    }
    return json.dumps(payload, indent=2)


def judge_with_gemini(request: JudgeRequest, model: str = "gemini-2.5-flash") -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for Gemini judging")

    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("google-genai is not installed. Run `uv sync --extra judge`.") from exc

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=build_judge_prompt(request),
        config={"response_mime_type": "application/json"},
    )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Gemini judge returned an empty response")
    return json.loads(text)