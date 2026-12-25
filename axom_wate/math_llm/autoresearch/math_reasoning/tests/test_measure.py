"""Tests for the parts of the real measurement that need no GPU."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import measure
from math_autoresearch import evaluation


def test_majority_takes_the_most_frequent_answer():
    assert measure.majority(["3", "4", "4"]) == "4"


def test_generation_stops_only_after_a_closed_box():
    assert measure.box_closed(r"so \boxed{\frac{1}{2}}$.")
    assert measure.box_closed(r"first \boxed{3}, then \boxed{\frac{1")
    for part in (r"so \frac{1}{2}", r"so \boxed{\frac{1", r"so \boxed{\frac{1}", r"so \boxed{\frac{1}{2}", r"so \boxed{\frac{1}{2} + 1"):
        assert not measure.box_closed(part), part


def test_comparison_gives_up_instead_of_hanging():
    class Slow:
        @staticmethod
        def is_symbolically_equivalent(answer, gold):
            while True:
                pass

    assert measure.equal_with_limit(Slow, "1", "1", seconds=1) is False
    assert measure.equal_with_limit(evaluation, "1/2", "0.5") is True
