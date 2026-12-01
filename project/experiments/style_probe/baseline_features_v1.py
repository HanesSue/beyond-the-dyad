"""Candidate corrections to frozen v0, retaining the same 18 coordinates.

F07 still measures rule-defined modal versus imperative candidates, not resolved
pragmatic directness. User interpretations are kept in separate review files.
"""

from __future__ import annotations

import re

import baseline_features as v0

FEATURES = v0.FEATURES
distance = v0.distance
VERSION = "development_v1_candidate"

AUXILIARY_QUESTION = re.compile(
    r"^\s*[\"']?\s*(?:(?:please|pls|plz)\s+)?do\s+(?:you|we|i|they|he|she|it)\b", re.I
)
# Deliberately narrow: observed imperative construction, not every initial talk.
TALK_REQUEST = re.compile(r"^\s*[\"']?\s*(?:(?:please|pls|plz)\s+)?talk\s+to\s+(?:me|us)\b", re.I)
CLAUSE_END = re.compile(r"\s*[\"')\]]*(?:[.!?;](?=\s|$)|$)")


def extract(text: str) -> dict:
    result = v0.extract(text)
    normalized = text.replace("’", "'")
    candidates, modal_hits, excluded_questions = [], [], []
    for index, sentence in enumerate(result["sentences"]):
        modal = v0.INDIRECT.search(sentence)
        imperative = v0.DIRECT.search(sentence) or TALK_REQUEST.search(sentence)
        if imperative and AUXILIARY_QUESTION.search(sentence):
            excluded_questions.append({"sentence": index, "text": sentence,
                                       "reason": "Initial do is an interrogative auxiliary, not evidence of an imperative."})
            imperative = None
        if modal or imperative:
            kind = "modal_question_form" if modal else "imperative_form_candidate"
            candidates.append({"sentence": index, "text": sentence, "form": kind})
        if modal:
            modal_hits.append({"sentence": index, "text": modal.group().strip()})
    result["features"]["F07"] = {
        "count": len(modal_hits), "opportunity": len(candidates),
        "valid": bool(candidates),
        "value": len(modal_hits) / len(candidates) if candidates else None,
        "hits": modal_hits, "candidate_units": candidates,
        "excluded_candidates": excluded_questions, "requires_manual_review": True,
        "note": "Candidate formal ratio only. Excludes do+subject auxiliary questions; adds talk to me/us imperatives. Modal forms are not an adjudication of user-perceived directness; semantic requests remain unvalidated.",
    }

    contracted = v0._matches(v0.CONTRACTED, normalized)
    expanded, excluded = [], []
    for hit in v0._matches(v0.EXPANSION_RE, normalized):
        negative = hit["text"].lower().endswith(" not")
        if not negative and CLAUSE_END.match(normalized[hit["end"]:]):
            excluded.append({**hit, "reason": "Clause-final affirmative expansion is not a free positive-contraction opportunity."})
        else:
            expanded.append(hit)
    opportunity = len(contracted) + len(expanded)
    result["features"]["F12"] = {
        "count": len(contracted), "opportunity": opportunity,
        "valid": opportunity > 0, "value": len(contracted) / opportunity if opportunity else None,
        "hits": contracted + expanded, "excluded_opportunities": excluded,
        "requires_manual_review": True,
        "note": "v0 conservative opportunities minus affirmative expansions at terminal punctuation or text end. Bare line breaks may wrap a complement and are not independently excluded. Negative contractions at clause end remain allowed. Lexical-have, dialect, s/d ambiguity and other grammar are still unresolved.",
    }
    result["baseline_version"] = VERSION
    result["revision_scope"] = ["F07 auxiliary do exclusion and talk-to-me/us imperative coverage",
                                "F12 clause-final affirmative opportunity exclusion"]
    result["global_warnings"] = [
        "Candidate v1 corrections; not a validated pragmatics or syntax parser",
        "Same 18 coordinates; F18 and all other coordinates inherited unchanged from v0",
        "F07 formal candidate labels do not overwrite user pragmatic interpretations",
        "No automatic quotation or game-order disambiguation; F07/F12/F18 require review",
    ]
    for feature in result["features"].values():
        assert 0 <= feature["count"] <= feature["opportunity"]
        assert (feature["value"] is None) == (feature["opportunity"] == 0)
    return result
