"""Shared answer extraction and math evaluation helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import sympy
from sympy.parsing.sympy_parser import parse_expr

try:
    from sympy.parsing.latex import parse_latex
except ImportError:  # pragma: no cover - optional parser backend
    parse_latex = None


BOXED_TOKEN = "\\boxed{"


@dataclass(frozen=True)
class AnswerScore:
    extracted_prediction: str
    extracted_gold: str
    boxed_exact: bool
    symbolic_equivalence: bool
    format_adherence: bool
    has_python_block: bool


def _extract_last_boxed(text: str) -> str | None:
    start = text.rfind(BOXED_TOKEN)
    if start < 0:
        return None
    cursor = start + len(BOXED_TOKEN)
    depth = 1
    chars: list[str] = []
    while cursor < len(text) and depth > 0:
        char = text[cursor]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                break
        if depth > 0:
            chars.append(char)
        cursor += 1
    return "".join(chars).strip() if chars else None


def _extract_last_math_span(text: str) -> str | None:
    matches = re.findall(r"\$(.+?)\$", text, flags=re.DOTALL)
    if matches:
        return matches[-1].strip()
    numeric_matches = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", text)
    if numeric_matches:
        return numeric_matches[-1].strip()
    return None


def extract_answer(text: str) -> str:
    boxed = _extract_last_boxed(text)
    if boxed:
        return boxed
    fallback = _extract_last_math_span(text)
    return fallback or text.strip()


def normalize_answer(text: str) -> str:
    cleaned = text.strip()
    cleaned = cleaned.replace("\n", " ")
    cleaned = cleaned.replace("\\left", "")
    cleaned = cleaned.replace("\\right", "")
    cleaned = cleaned.replace("$", "")
    cleaned = cleaned.replace(",", "")
    cleaned = re.sub(r"\s+", "", cleaned)
    return cleaned.rstrip(".")


def _latex_to_expr(text: str) -> str:
    expr = text
    expr = expr.replace("^", "**")
    expr = expr.replace("\\cdot", "*")
    expr = expr.replace("\\times", "*")
    expr = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", expr)
    expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", expr)
    expr = expr.replace("{", "(").replace("}", ")")
    return expr


def _to_sympy(candidate: str):
    if not candidate:
        raise ValueError("empty candidate")
    normalized = normalize_answer(candidate)
    if parse_latex is not None and "\\" in normalized:
        try:
            return parse_latex(normalized)
        except Exception:
            pass  # fall through to regex-based parser
    return parse_expr(_latex_to_expr(normalized), evaluate=True)


def is_symbolically_equivalent(prediction: str, gold: str) -> bool:
    norm_prediction = normalize_answer(prediction)
    norm_gold = normalize_answer(gold)
    if not norm_prediction or not norm_gold:
        return False
    if norm_prediction == norm_gold:
        return True
    try:
        pred_expr = _to_sympy(norm_prediction)
        gold_expr = _to_sympy(norm_gold)
    except Exception:
        return False
    try:
        simplified = sympy.simplify(pred_expr - gold_expr)
    except Exception:
        return False
    return simplified == 0


def has_tagged_thinking(text: str) -> bool:
    return "<think>" in text and "</think>" in text


def has_python_block(text: str) -> bool:
    return "```python" in text or "``` py" in text


def score_response(
    response: str,
    gold_answer: str,
    require_think: bool = False,
    require_code: bool = False,
) -> AnswerScore:
    extracted_prediction = extract_answer(response)
    extracted_gold = extract_answer(gold_answer)
    boxed_exact = normalize_answer(extracted_prediction) == normalize_answer(extracted_gold)
    symbolic_equivalence = is_symbolically_equivalent(extracted_prediction, extracted_gold)
    adheres = "\\boxed{" in response
    if require_think:
        adheres = adheres and has_tagged_thinking(response)
    if require_code:
        adheres = adheres and has_python_block(response)
    return AnswerScore(
        extracted_prediction=extracted_prediction,
        extracted_gold=extracted_gold,
        boxed_exact=boxed_exact,
        symbolic_equivalence=symbolic_equivalence,
        format_adherence=adheres,
        has_python_block=has_python_block(response),
    )


def aggregate_scores(scores: Iterable[AnswerScore]) -> dict[str, float]:
    items = list(scores)
    if not items:
        return {
            "boxed_exact": 0.0,
            "symbolic_equivalence": 0.0,
            "format_adherence": 0.0,
            "tool_exec_pass_rate": 0.0,
        }
    count = len(items)
    return {
        "boxed_exact": sum(score.boxed_exact for score in items) / count,
        "symbolic_equivalence": sum(score.symbolic_equivalence for score in items) / count,
        "format_adherence": sum(score.format_adherence for score in items) / count,
        "tool_exec_pass_rate": sum(score.has_python_block for score in items) / count,
    }