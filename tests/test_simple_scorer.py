"""Tests for the diagnostic simple scorer using made-up (non-held-out) examples."""

from __future__ import annotations

from rag.eval.simple_scorer import (
    DIAGNOSTIC_LABEL,
    _extract_numbers,
    score_answer,
)


def _verdict(expected: str, answer: str, **kw: object) -> str:
    return str(score_answer(expected, answer, **kw)["verdict"])


def test_required_numbers_come_from_main_text_not_parentheses() -> None:
    # Parenthesised context is supporting detail, not required numbers.
    out = score_answer(
        "12.5% (with 3% exposure and 4% adoption).",
        "The result is 12.5%.",
    )
    assert out["verdict"] == "correct"
    assert out["required_numbers"] == ["12.5"]
    assert out["optional_numbers"] == ["3", "4"]

    missing_main = score_answer(
        "12.5% (with 3% exposure and 4% adoption).",
        "There is a 3% exposure.",
    )
    assert missing_main["verdict"] == "incorrect"
    assert missing_main["missing_numbers"] == ["12.5"]


def test_numbers_already_in_the_question_are_not_required() -> None:
    # Years that the question itself restates are lookup keys, not required answers.
    out = score_answer(
        "Adoption was 40% in 2023 and 52% in 2024.",
        "Adoption rose to 52%.",
        query="What was adoption in 2023 and 2024?",
    )
    assert out["required_numbers"] == ["40", "52"]
    assert out["optional_numbers"] == ["2023", "2024"]
    assert out["verdict"] == "review"
    assert out["missing_numbers"] == ["40"]

    fully = score_answer(
        "Adoption was 40% in 2023 and 52% in 2024.",
        "Adoption rose from 40% to 52%.",
        query="What was adoption in 2023 and 2024?",
    )
    assert fully["verdict"] == "correct"


def test_all_required_numbers_without_wording_go_to_review() -> None:
    # A bare number with no words to confirm units is not called correct.
    out = score_answer("The gain was 27.5 percentage points.", "27.5")
    assert out["verdict"] == "review"
    assert "no words" in out["reason"]


def test_partial_numbers_go_to_review_and_none_is_incorrect() -> None:
    partial = score_answer(
        "Exposure 70%, adoption 25%, time savings 7%.", "Exposure was 70%."
    )
    assert partial["verdict"] == "review"
    assert partial["missing_numbers"] == ["25", "7"]

    none = score_answer(
        "Exposure 70%, adoption 25%, time savings 7%.", "I cannot tell from this."
    )
    assert none["verdict"] == "incorrect"


def test_expected_abstention_and_answer_abstention() -> None:
    assert _verdict(
        "I don't know based on the documents.", "I don't know.", should_abstain=True
    ) == "correct"
    assert _verdict(
        "I don't know based on the documents.", "It was 5%.", should_abstain=True
    ) == "incorrect"
    assert _verdict("It cost 5 units.", "I don't know.", abstained=True) == "incorrect"
    assert _verdict("It cost 5 units.", "I don't know based on the documents.") == (
        "incorrect"
    )


def test_validation_rejected_answer_is_incorrect() -> None:
    out = score_answer("It cost 5 units.", "It cost 5 units.", validation_rejected=True)
    assert out["verdict"] == "incorrect"


def test_judgement_call_expected_answers_always_go_to_review() -> None:
    for expected in (
        "Ambiguous: several figures are reported; clarify which one.",
        "Either abstain or ask which metric is meant.",
    ):
        assert _verdict(expected, "The figure is 5.") == "review"
        # An abstaining answer to a judgement-call expected answer is also not
        # auto-scored: abstention here is defensible, so leave it for a human.
        assert _verdict(expected, "I don't know.") == "review"


def test_non_numeric_expected_answer_uses_word_coverage_only() -> None:
    out = score_answer(
        "Masked language modelling and next sentence prediction.",
        "The two objectives are masked language modelling and next sentence prediction.",
    )
    assert out["verdict"] == "correct"
    weak = score_answer(
        "Masked language modelling and next sentence prediction.",
        "Something else entirely.",
    )
    assert weak["verdict"] == "review"


def test_number_extraction_skips_identifiers() -> None:
    assert _extract_numbers("GPT-3 has 175 billion parameters.") == [175]
    assert _extract_numbers("o1 scored 74.4% on the exam in 2024.") == [74.4, 2024]
    assert _extract_numbers("a range of 21-40% across tasks") == [21, 40]
    assert _extract_numbers("$13.8B in 2024") == [13.8, 2024]
    assert _extract_numbers("276,300 robots") == [276300]
    assert _extract_numbers("declined by -4.4%") == [-4.4]


def test_reference_labels_are_removed_before_number_extraction() -> None:
    from rag.eval.simple_scorer import _strip_refs

    assert _extract_numbers(_strip_refs("Table 9 (p.18) lists 70% exposure.")) == [70]
    assert _extract_numbers(_strip_refs("See pp.20-21 and Figure 4.4.1 for 3.17.")) == [3.17]


def test_scorer_is_labelled_diagnostic() -> None:
    assert DIAGNOSTIC_LABEL == "diagnostic, not blind"
