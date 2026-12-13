"""Diplomatic span scores, the proposal gate, and the training firewall."""

from __future__ import annotations

import json
from pathlib import Path

from historical_ocr.ml.diplomatic_eval import (
    FIREWALL,
    _windows,
    best_span,
    diplomatic_normalize,
    entity_report,
    ground_proposal,
    illegible_fills,
    load_slice,
    record_is_firewalled,
    score_hypothesis,
    span_errors,
)
from historical_ocr.ml.gt_eval import normalize_for_eval


def test_long_s_is_not_folded() -> None:
    assert "\u017f" in diplomatic_normalize("Con\u017fumptions")
    assert "\u017f" not in normalize_for_eval("Con\u017fumptions")


def test_recovery_ignores_text_outside_the_span() -> None:
    ref = "a few dooks above the Bank of"
    hyp = "masthead noise\nIn Market street, a few dooks above the Bank of Delaware.\nmore ads"
    scored = span_errors(ref, hyp)
    assert scored["recovery_cer"] == 0.0
    assert scored["deletions"] == 0


def test_normalized_spelling_is_not_a_match() -> None:
    ref = "a few dooks above the Bank of"
    fixed = span_errors(ref, "a few doors above the Bank of")
    kept = span_errors(ref, "a few dooks above the Bank of")
    assert fixed["recovery_cer"] > kept["recovery_cer"] == 0.0


def test_long_s_agreement() -> None:
    kept = span_errors("Con\u017fumptions.", "Con\u017fumptions.")
    folded = span_errors("Con\u017fumptions.", "Consumptions.")
    assert kept["long_s_agreement"] == 1.0
    assert folded["long_s_kept"] == 0
    assert folded["long_s_ref"] == 1


def test_entity_card_is_case_sensitive() -> None:
    entities = [{"id": "printer", "kind": "person", "text": "JOSEPH JONES"}]
    assert entity_report("BY JOSEPH JONES,", entities)["hits"] == 1
    assert entity_report("by joseph jones,", entities)["hits"] == 0


def test_illegible_fill_counts() -> None:
    assert illegible_fills("the [illegible] road", "the Boston road") == 1
    assert illegible_fills("the [illegible] road", "the [illegible] road") == 0


def test_proposal_cannot_replace_pero_spelling() -> None:
    result = ground_proposal(
        ["In Market street, a few dooks above the Bank of"],
        ["In Market street, a few doors above the Bank of"],
    )
    assert result["lines"] == ["In Market street, a few dooks above the Bank of"]
    assert result["rejected_count"] == 1
    assert "doors" in result["unsupported_tokens"]
    accepted = ground_proposal(
        ["In Market street, a few dooks above the Bank of"],
        ["In Market street, a few doors above the Bank of"],
        human_accept={0: "In Market street, a few doors above the Bank of"},
    )
    assert "doors" in accepted["lines"][0]
    assert accepted["human_replaced"] == [0]


def test_short_lines_do_not_hide_a_checked_span() -> None:
    """A token ranking of the shortest lines drops the real span."""
    ref = "proaching Con\u017fumptions."
    decoys = ["i" * k for k in range(1, 12)]
    hyp = "\n".join(decoys + ["approaching Confumptions,"])
    scored = best_span(ref, hyp)
    assert "approaching" in scored["window"]
    assert scored["recovery_cer"] < 0.2


def test_best_span_matches_every_window() -> None:
    ref = "a few dooks above the Bank of"
    hyp = "\n".join(
        [
            "i",
            "ii",
            "noise",
            "In Market street, a few dooks above the Bank of Delaware.",
            "more ads",
            "doors above the Bank",
        ]
    )
    got = best_span(ref, hyp)
    best = None
    for chunk in _windows(hyp, len(ref.splitlines())):
        scored = span_errors(ref, chunk)
        if best is None or (scored["recovery_cer"], scored["inner_insertions"]) < (
            best["recovery_cer"],
            best["inner_insertions"],
        ):
            best = scored
    assert best is not None
    assert got["recovery_cer"] == best["recovery_cer"]
    assert got["inner_insertions"] == best["inner_insertions"]


def test_score_finds_span_inside_a_page() -> None:
    page = {
        "record_id": "demo",
        "lines": ["BY JOSEPH JONES,", "a few dooks above the Bank of"],
        "entities": [{"id": "printer", "kind": "person", "text": "JOSEPH JONES"}],
    }
    hyp = "noise\nBY JOSEPH JONES,\na few dooks above the Bank of\nDelaware."
    scored = score_hypothesis(page, hyp)
    assert scored["recovery_cer"] == 0.0
    assert scored["entity_hits"] == 1


def test_firewall_predicate_and_slice() -> None:
    assert record_is_firewalled({"firewall": FIREWALL, "split": "diplomatic"})
    assert record_is_firewalled({"text": "diplomatic/slice.json"})
    assert not record_is_firewalled({"split": "train", "text": "train/text/a.txt"})
    root = Path(__file__).resolve().parents[1]
    pages = load_slice(root / "data/newspaper_gt/diplomatic/slice.json")
    assert len(pages) == 8
    blob = json.dumps(pages)
    assert "dooks" in blob
    assert "Richaid" in blob
