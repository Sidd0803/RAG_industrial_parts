"""Tests for answer-evidence retrieval evaluation.

Covers the plan's required failure modes: preamble-only retrieval, correct
answer retrieval, multi-chunk evidence, normalization, partial matches, wrong
SKU, empty retrieval, and malformed requirements.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evidence_match import (  # noqa: E402
    normalize,
    requirement_satisfied,
    evaluate_requirements,
    document_hit,
)

SKU = "FIN-MILEAGE-REIMBURSEM-0065"
REQ = {"sku": SKU, "anchor": "Standard Limit Or Threshold", "value": "30 calendar days"}


def chunk(sku, text, idx=0, score=0.7):
    return {"sku": sku, "text": text, "chunk_index": idx, "score": score}


# --- normalization ---------------------------------------------------------

def test_normalize_case_and_whitespace():
    assert normalize("  Standard   LIMIT  ") == normalize("standard limit")


def test_normalize_unicode_quotes_and_dashes():
    assert normalize("$500–$2,500") == normalize("$500-$2500")
    assert normalize("don’t") == normalize("don't")


def test_normalize_punctuation_and_linebreaks():
    assert normalize("30 calendar days.") == normalize("30\ncalendar  days")


# --- correct answer retrieval ---------------------------------------------

def test_correct_answer_retrieved_passes():
    chunks = [chunk(SKU, "Policy Details:\n- Standard Limit Or Threshold: 30 calendar days\n")]
    assert requirement_satisfied(REQ, chunks) is True


def test_normalized_match_passes_despite_formatting():
    chunks = [chunk(SKU, "policy details\nstandard  limit or threshold : 30 CALENDAR days!!")]
    assert requirement_satisfied(REQ, chunks) is True


# --- preamble-only retrieval (the baseline failure mode) -------------------

def test_preamble_only_fails():
    # Only the header chunk retrieved: matching SKU, but no answer content.
    chunks = [chunk(SKU, f"Document ID: {SKU}\nSKU: {SKU}")]
    assert requirement_satisfied(REQ, chunks) is False
    # document_hit is True (SKU present) while evidence is False -> wrong-content.
    assert document_hit([SKU], chunks) is True


# --- wrong SKU -------------------------------------------------------------

def test_correct_text_wrong_sku_fails():
    other = "FIN-MILEAGE-REIMBURSEM-0051"
    chunks = [chunk(other, "Standard Limit Or Threshold: 30 calendar days")]
    assert requirement_satisfied(REQ, chunks) is False


# --- partial matches -------------------------------------------------------

def test_anchor_without_value_fails():
    chunks = [chunk(SKU, "Standard Limit Or Threshold: 90 calendar days")]
    assert requirement_satisfied(REQ, chunks) is False


def test_value_without_anchor_fails():
    chunks = [chunk(SKU, "Submission deadline is 30 calendar days for filing")]
    # value present but the field anchor is absent -> not a confident match.
    # ("standard limit or threshold" is not in the text)
    assert requirement_satisfied(REQ, chunks) is False


def test_anchor_and_value_in_separate_chunks_same_sku_fails():
    # A single requirement needs anchor+value in the SAME chunk.
    chunks = [
        chunk(SKU, "Standard Limit Or Threshold:", idx=3),
        chunk(SKU, "30 calendar days", idx=6),
    ]
    assert requirement_satisfied(REQ, chunks) is False


# --- multi-chunk / multi-requirement evidence ------------------------------

def test_distinct_requirements_satisfied_across_chunks():
    reqs = [
        {"sku": SKU, "anchor": "Status", "value": "deprecated"},
        {"sku": SKU, "anchor": "Superseded By", "value": "HR-SICK-LEAVE-0002"},
    ]
    chunks = [
        chunk(SKU, "Status: deprecated\nPolicy Level: x", idx=0),
        chunk(SKU, "Superseded By: HR-SICK-LEAVE-0002\nNotes: ...", idx=6),
    ]
    res = evaluate_requirements(reqs, chunks)
    assert res["evidence_hit"] is True
    assert res["coverage"] == 1.0


def test_partial_coverage_fails_binary_keeps_fraction():
    reqs = [
        {"sku": SKU, "anchor": "Status", "value": "deprecated"},
        {"sku": SKU, "anchor": "Superseded By", "value": "HR-SICK-LEAVE-0002"},
    ]
    chunks = [chunk(SKU, "Status: deprecated")]
    res = evaluate_requirements(reqs, chunks)
    assert res["evidence_hit"] is False
    assert res["coverage"] == 0.5


# --- empty retrieval -------------------------------------------------------

def test_empty_retrieval_fails():
    res = evaluate_requirements([REQ], [])
    assert res["evidence_hit"] is False
    assert res["coverage"] == 0.0
    assert document_hit([SKU], []) is False


# --- malformed requirements ------------------------------------------------

def test_empty_requirements_list_is_not_a_hit():
    res = evaluate_requirements([], [chunk(SKU, "anything")])
    assert res["evidence_hit"] is False
    assert res["total"] == 0


def test_empty_anchor_or_value_never_matches():
    assert requirement_satisfied({"sku": SKU, "anchor": "", "value": "30 calendar days"},
                                 [chunk(SKU, "30 calendar days")]) is False
    assert requirement_satisfied({"sku": SKU, "anchor": "Threshold", "value": ""},
                                 [chunk(SKU, "Threshold: x")]) is False
