"""Tests for evidence-requirement generation (build_evidence_requirements.py).

Proves correct structured derivation for approval workflows, buried exceptions,
and eligibility, plus loud failure on ambiguity, and that all 150 generated
items remain valid against their structured sources.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import build_evidence_requirements as B  # noqa: E402
from evidence_match import normalize  # noqa: E402

GOLDEN = json.load(open(ROOT / "data_new" / "company_policy_golden_test_set_150.json"))


@pytest.fixture(scope="module")
def docs():
    return B.load_corpus()


def _item(query_type):
    return [x for x in GOLDEN if x["query_type"] == query_type]


# --- approval workflow: correct row selection ------------------------------

def _approval_value(item, docs):
    reqs, errors = B.derive(item, docs)
    assert not errors, errors
    assert len(reqs) == 1
    return reqs[0]


def test_standard_workflow_selects_standard_row(docs):
    item = next(x for x in _item("approval_workflow")
                if "standard request within published threshold" in x["query"].lower())
    r = _approval_value(item, docs)
    assert r["anchor"] == "standard request within published threshold"
    assert r["source"] == "approval_row"


def test_exception_workflow_selects_exception_row(docs):
    item = next(x for x in _item("approval_workflow")
                if "exception, high-risk request" in x["query"].lower())
    r = _approval_value(item, docs)
    assert r["anchor"] == "exception, high-risk request, or request above threshold"


def test_regulated_data_workflow_selects_regulated_row(docs):
    item = next(x for x in _item("approval_workflow")
                if "regulated data, government customer" in x["query"].lower())
    r = _approval_value(item, docs)
    assert r["anchor"] == "regulated data, government customer, production access, or legal hold impact"


def test_each_approval_requirement_matches_its_matrix_row(docs):
    for item in _item("approval_workflow"):
        r = _approval_value(item, docs)
        d = docs[item["relevant_skus"][0]]
        row = next(row for row in d["approval_matrix"]
                   if row["condition"] == r["anchor"])
        assert r["value"] == row["approver"]


def test_approval_value_appears_in_golden_answer(docs):
    # Regression: catches the previously-mismapped approval requirements.
    for item in _item("approval_workflow"):
        r = _approval_value(item, docs)
        assert normalize(r["value"]).strip() in normalize(item["ground_truth_answer"]), item["query"]


def test_ambiguous_workflow_condition_fails_loudly(docs):
    # Craft an item whose query matches zero matrix conditions.
    base = _item("approval_workflow")[0]
    bad = dict(base, query="Who approves something undefined under Nothing Workflow?")
    reqs, errors = B.derive(bad, docs)
    assert errors and not reqs


# --- buried exceptions: full clause retained -------------------------------

def test_exception_clause_full_not_truncated(docs):
    for item in _item("exception_buried_info"):
        reqs, errors = B.derive(item, docs)
        assert not errors, errors
        val = reqs[0]["value"]
        notes = docs[item["relevant_skus"][0]]["notes"]
        expected = B._exception_clause(notes)
        assert val == expected
        # full clause keeps trailing conditions (approval/consent/duration/expiry)
        assert len(val.split()) > 8


def test_exception_clause_retains_consent_and_expiry_phrases(docs):
    vals = [B.derive(x, docs)[0][0]["value"] for x in _item("exception_buried_info")]
    joined = " || ".join(vals)
    assert "written customer consent" in joined
    assert "expires after 14 calendar days" in joined
    assert "HRBP and Legal approval" in joined


def test_missing_exception_marker_fails(docs):
    item = dict(_item("exception_buried_info")[0])
    # point at a doc whose notes lack "Exception:" by faking the corpus lookup
    fake_docs = dict(docs)
    sku = item["relevant_skus"][0]
    fake_docs[sku] = dict(docs[sku], notes="No marker here.")
    reqs, errors = B.derive(item, fake_docs)
    assert errors and not reqs


# --- eligibility: topic + department per relevant doc ----------------------

def test_eligibility_requires_topic_and_department(docs):
    for item in _item("multi_condition_eligibility"):
        reqs, errors = B.derive(item, docs)
        assert not errors, errors
        for sku in item["relevant_skus"]:
            anchors = {r["anchor"] for r in reqs if r["sku"] == sku}
            assert "Topic" in anchors and "Department" in anchors


def test_eligibility_values_match_structured_fields(docs):
    for item in _item("multi_condition_eligibility"):
        reqs, _ = B.derive(item, docs)
        for r in reqs:
            d = docs[r["sku"]]
            assert B._structured_association_ok(r, d), r


# --- full build remains valid ----------------------------------------------

def test_all_150_generate_and_validate(docs):
    errors = []
    count = 0
    for item in GOLDEN:
        reqs, derive_errors = B.derive(item, docs)
        errors.extend(derive_errors)
        errors.extend(B.validate(reqs, docs, item["query"]))
        count += len(reqs)
    assert not errors, errors[:10]
    assert count > 0


def test_validation_rejects_wrong_structured_value(docs):
    # A requirement whose value doesn't match its structured source must fail.
    item = _item("single_policy_lookup")[0]
    reqs, _ = B.derive(item, docs)
    tampered = dict(reqs[0], value="totally wrong value xyz")
    errors = B.validate([tampered], docs, item["query"])
    assert errors
