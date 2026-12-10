from __future__ import annotations

from lab_ask_why.hard_negatives import (
    direction_edit,
    entities,
    generate_hard_negatives,
    negation_edit,
    numeric_edit,
    paraphrase_control,
)


def test_numeric_edit_quantities_only():
    assert numeric_edit("In 120 patients the rate was 35%.") == "In 40 patients the rate was 35%."
    assert numeric_edit("The rate rose to 35%.") == "The rate rose to 11%."
    assert numeric_edit("interleukin 2 receptor") is None
    assert numeric_edit("type 1 diabetes in 2010") is None
    assert numeric_edit("p = 0.03 overall") is None
    assert numeric_edit("IL-6 levels") is None


def test_direction_and_negation_edits():
    assert direction_edit("Treatment increased survival.") == "Treatment decreased survival."
    assert direction_edit("Higher doses helped.") == "Lower doses helped."
    assert direction_edit("No change was seen.") is None
    assert negation_edit("The drug was effective.") == "The drug was not effective."
    assert negation_edit("There was no significant effect.") == "There was a significant effect."
    assert negation_edit("Levels did not change.") == "Levels did change."
    assert negation_edit("Cells grew fast.") is None


def test_paraphrase_preserves_meaning_words():
    assert paraphrase_control("Patients showed significantly better outcomes.") == (
        "Subjects demonstrated markedly better outcomes."
    )
    assert paraphrase_control("Cells grew fast.") is None


def _corpus():
    corpus = {
        1: {"title": "A", "abstract": ["Background text.", "Drug X increased survival in 120 patients by 35%.",
                                       "TP53 was activated in tumours.", "Other notes here."]},
        2: {"title": "B", "abstract": ["Intro.", "Knockout of BRCA1 was associated with higher risk.", "End."]},
        3: {"title": "C", "abstract": ["Method.", "MYC levels did not change.", "Done."]},
    }
    claims = [
        {"id": 10, "claim": "Drug X improves survival via TP53.", "evidence": {"1": [{"sentences": [1, 2], "label": "SUPPORT"}]}},
        {"id": 11, "claim": "BRCA1 loss raises risk.", "evidence": {"2": [{"sentences": [1], "label": "SUPPORT"}]}},
        {"id": 12, "claim": "MYC is unchanged.", "evidence": {"3": [{"sentences": [1], "label": "CONTRADICT"}]}},
    ]
    return corpus, claims


def test_generate_is_deterministic_balanced_and_filters_forbidden():
    corpus, claims = _corpus()
    a = generate_hard_negatives(claims, corpus, seed=0)
    b = generate_hard_negatives(claims, corpus, seed=0)
    assert [p.edited for p in a.pairs] == [p.edited for p in b.pairs]
    kinds = {p.kind for p in a.pairs}
    assert {"numeric", "direction", "negation"} <= kinds
    assert all(p.claim_id != "12" for p in a.pairs)  # contradicting rationales are not edited
    assert a.stats["n_controls"] <= a.stats["n_edits"]
    for p in a.pairs:
        assert p.label == {"numeric": "CONTRADICT", "direction": "CONTRADICT", "negation": "CONTRADICT",
                           "entity_swap": "NEI", "paraphrase": "SUPPORT", "noinfo_adjacent": "NEI"}[p.kind]
        if p.is_edit:
            assert p.edited in p.sentences and p.edited != p.original
    f = generate_hard_negatives(claims, corpus, forbidden_texts=["Is TP53 relevant?"], seed=0)
    assert all("tp53" not in entities(p.context) for p in f.pairs)
    assert sum(f.stats["dropped_for_forbidden_entities"].values()) > 0
    capped = generate_hard_negatives(claims, corpus, max_edits=2, seed=0)
    assert capped.stats["n_edits"] == 2 and capped.stats["n_controls"] <= 2


def test_entity_swap_replaces_every_mention():
    corpus = {
        1: {"title": "T", "abstract": ["BCL2 loss killed cells and validated BCL2 as a target."]},
        2: {"title": "U", "abstract": ["CDK5 was measured."]},
    }
    claims = [
        {"id": 1, "claim": "BCL2 is a target.", "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]}},
        {"id": 2, "claim": "CDK5 is measured.", "evidence": {"2": [{"sentences": [0], "label": "SUPPORT"}]}},
    ]
    hs = generate_hard_negatives(claims, corpus, seed=0)
    sw = [p for p in hs.pairs if p.kind == "entity_swap" and p.claim_id == "1"]
    assert sw and "BCL2" not in sw[0].context and "CDK5" in sw[0].context
