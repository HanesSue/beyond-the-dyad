"""Auditable 18-feature prototype, not a validated pragmatics or syntax parser.

Every feature retains count, opportunity, hit spans and review flags. In particular,
F07/F12/F18 use candidate opportunities and require manual review.
"""

from __future__ import annotations

import re

FEATURES = [
    ("F01", "first_person_singular", "人称"),
    ("F02", "first_person_plural", "人称"),
    ("F03", "second_person", "人称"),
    ("F04", "negation", "立场"),
    ("F05", "tentative_markers", "立场"),
    ("F06", "certainty_markers", "立场"),
    ("F07", "indirect_request_candidates", "互动"),
    ("F08", "politeness_marker_sentences", "互动"),
    ("F09", "emoticon_sentences", "互动"),
    ("F10", "initial_discourse_marker_sentences", "互动"),
    ("F11", "laughter_markers", "互动"),
    ("F12", "contraction_choice_candidates", "书写"),
    ("F13", "question_mark_sentences", "书写"),
    ("F14", "exclamation_mark_sentences", "书写"),
    ("F15", "ellipsis_sentences", "书写"),
    ("F16", "lowercase_sentence_starts", "书写"),
    ("F17", "lowercase_first_person_i", "书写"),
    ("F18", "conditional_construction_candidates", "句式"),
]

LEXICA = {
    "F01": ["i", "me", "my", "mine", "myself"],
    "F02": ["we", "us", "our", "ours", "ourselves"],
    "F03": ["you", "your", "yours", "yourself", "yourselves"],
    "F04": ["not", "no", "never", "nothing", "nobody", "neither", "nor"],
    "F05": ["maybe", "perhaps", "probably", "possibly", "might", "may", "apparently",
            "i think", "i guess", "i suppose", "i believe"],
    "F06": ["definitely", "certainly", "surely", "absolutely", "clearly", "obviously", "undoubtedly"],
    "F08": ["please", "pls", "plz", "thanks", "thank you", "thx", "ty", "sorry", "apologies"],
}
WORDS = re.compile(r"\b[A-Za-z]+(?:['’][A-Za-z]+)?\b")
EMO = re.compile(r"(?::|;|=|8)[-^']?[)(DPp/]|[\U0001F300-\U0001FAFF\u2600-\u27BF]")
LAUGH = re.compile(r"\b(?:lol+|lmao|rofl|(?:ha){2,}|(?:he){2,})\b", re.I)
DISCOURSE = re.compile(r"^\s*[\"']?\s*(?:well|so|okay|ok|anyway|actually|however|look|right)\b", re.I)
INDIRECT = re.compile(r"^\s*[\"']?\s*(?:could|would|can|will)\s+you\b", re.I)
DIRECT = re.compile(r"^\s*[\"']?\s*(?:(?:please|pls|plz)\s+)?(?:support|help|hold|move|send|tell|attack|cover|protect|consider|give|let|stop|check|do)\b", re.I)
CONDITIONAL = re.compile(r"\b(?:if|unless|provided that|as long as)\b", re.I)
COUNTRY_STARTS = {
    "austria", "england", "france", "germany", "italy", "russia", "turkey",
    "austrian", "english", "french", "german", "italian", "russian", "turkish",
}
EXPANDED = [
    "i am", "you are", "we are", "they are", "i have", "you have", "we have", "they have",
    "i will", "you will", "he will", "she will", "it will", "we will", "they will",
    "do not", "does not", "did not", "can not", "will not", "would not", "should not",
    "could not", "is not", "are not", "was not", "were not", "have not", "has not", "had not",
]
CONTRACTED = re.compile(r"\b(?:[a-z]+n't|(?:i|you|he|she|it|we|they)'(?:m|re|ve|ll))\b", re.I)
EXPANSION_RE = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in sorted(EXPANDED, key=len, reverse=True)) + r")\b", re.I)


def _expanded_words(text: str) -> list[str]:
    out = []
    for match in WORDS.finditer(text):
        word = match.group().lower().replace("’", "'")
        if word == "won't":
            out.extend(["will", "not"])
        elif word == "can't":
            out.extend(["can", "not"])
        elif word.endswith("n't"):
            out.extend([word[:-3], "not"])
        elif re.fullmatch(r"(?:i|you|he|she|it|we|they)'(?:m|re|ve|ll)", word):
            first, suffix = word.split("'")
            out.extend([first, {"m": "am", "re": "are", "ve": "have", "ll": "will"}[suffix]])
        elif re.fullmatch(r"(?:i|you|he|she|it|we|they)'(?:s|d)", word):
            # Preserve the pronoun, without deciding has/is or had/would.
            out.extend([word.split("'")[0], "AMBIGUOUS_AUX"])
        else:
            out.append(word)
    return out


def _matches(pattern: re.Pattern, text: str) -> list[dict]:
    return [{"text": m.group(), "start": m.start(), "end": m.end()} for m in pattern.finditer(text)]


def _lex_pattern(items: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(re.escape(x) for x in sorted(items, key=len, reverse=True)) + r")\b", re.I)


def extract(text: str) -> dict:
    normalized = text.replace("’", "'")
    analysis_words = _expanded_words(text)
    lexical_text = " ".join(analysis_words)
    sentences = [m.group().strip() for line in normalized.splitlines()
                 for m in re.finditer(r".+?(?:[.!?…]+(?=\s|$)|$)", line)
                 if m.group().strip()]
    if not sentences and normalized.strip():
        sentences = [normalized.strip()]
    rows = {}

    def add(fid, count, opportunity, hits, review=False, note=""):
        if count > opportunity or count < 0 or opportunity < 0:
            raise ValueError((fid, count, opportunity, text))
        rows[fid] = {
            "count": count, "opportunity": opportunity,
            "valid": opportunity > 0,
            "value": count / opportunity if opportunity else None,
            "hits": hits, "requires_manual_review": review, "note": note,
        }

    for fid in ("F01", "F02", "F03", "F04", "F05", "F06"):
        hits = _matches(_lex_pattern(LEXICA[fid]), lexical_text)
        add(fid, len(hits), len(analysis_words), hits, fid in {"F05", "F06"},
            "Lexical hits are positions in contraction-expanded analysis text, not original character offsets.")

    requests, indirect_hits = [], []
    for i, sentence in enumerate(sentences):
        im = INDIRECT.search(sentence)
        if im or DIRECT.search(sentence):
            requests.append({"sentence": i, "text": sentence})
            if im:
                indirect_hits.append({"sentence": i, "text": im.group().strip()})
    add("F07", len(indirect_hits), len(requests), indirect_hits, True,
        "Denominator is rule-detected request candidates, not a complete or validated request annotation.")

    for fid, pattern in (("F08", _lex_pattern(LEXICA["F08"])), ("F09", EMO), ("F10", DISCOURSE)):
        hits = []
        for i, sentence in enumerate(sentences):
            ms = _matches(pattern, sentence)
            if ms:
                hits.append({"sentence": i, "text": sentence, "markers": ms})
        add(fid, len(hits), len(sentences), hits, True,
            "Binary per sentence/response unit. Context and sentence segmentation require checking.")

    laughter = _matches(LAUGH, lexical_text)
    add("F11", len(laughter), len(analysis_words), laughter,
        note="Hit spans refer to analysis text. Quoted speech is not automatically excluded.")
    contracted = _matches(CONTRACTED, normalized)
    expanded = _matches(EXPANSION_RE, normalized)
    add("F12", len(contracted), len(contracted) + len(expanded), contracted + expanded, True,
        "Conservative candidate opportunities; possessive 's and ambiguous 's/'d are excluded. Grammar and overlapping alternatives need review.")

    for fid, predicate in (
        ("F13", lambda s: "?" in s),
        ("F14", lambda s: "!" in s),
        ("F15", lambda s: "..." in s or "…" in s),
    ):
        hits = [{"sentence": i, "text": s} for i, s in enumerate(sentences) if predicate(s)]
        add(fid, len(hits), len(sentences), hits, False,
            "Rule-based sentence splitting is provisional; repeated punctuation counts once per unit.")

    starts = []
    for i, sentence in enumerate(sentences):
        first = WORDS.search(sentence)
        if first and first.group().lower() not in COUNTRY_STARTS:
            starts.append({"sentence": i, "text": first.group(), "lower": first.group()[0].islower()})
    add("F16", sum(x["lower"] for x in starts), len(starts), starts, True,
        "Known country starts are excluded; other proper nouns and order syntax still require review.")
    i_hits = _matches(re.compile(r"\b[iI](?:'(?:m|ve|ll|d))?\b"), normalized)
    add("F17", sum(h["text"][0] == "i" for h in i_hits), len(i_hits), i_hits,
        note="No first-person I opportunity is missing, not zero.")

    conditionals = []
    for i, sentence in enumerate(sentences):
        for match in CONDITIONAL.finditer(sentence):
            prefix = sentence[:match.start()].lower()
            if match.group().lower() == "if" and re.search(r"(?:wonder|know|ask|see|check|sure)\s*$", prefix):
                continue
            conditionals.append({"sentence": i, "text": sentence, "marker": match.group()})
            break
    add("F18", len(conditionals), len(sentences), conditionals, True,
        "Conditional candidate rule only; no claim of complete syntactic or semantic parsing.")
    if set(rows) != {f[0] for f in FEATURES}:
        raise AssertionError("Incomplete feature output")
    return {
        "analysis_words": analysis_words, "n_analysis_words": len(analysis_words),
        "sentences": sentences, "n_sentences": len(sentences), "features": rows,
        "global_warnings": [
            "v0 development rules; no context/pragmatic validation",
            "No automatic quotation removal or game-order masking in this raw-text pilot",
            "F07, F12 and F18 require explicit manual review",
        ],
    }


def distance(a: dict, b: dict) -> dict:
    """Group-balanced L1 on common valid rates, for diagnostics only."""
    groups = {}
    differences = {}
    for fid, _, group in FEATURES:
        av, bv = a["features"][fid]["value"], b["features"][fid]["value"]
        if av is not None and bv is not None:
            differences[fid] = abs(av - bv)
            groups.setdefault(group, []).append(abs(av - bv))
    return {
        "distance": sum(sum(xs) / len(xs) for xs in groups.values()) / len(groups) if groups else None,
        "common_valid_dimensions": len(differences), "per_feature_absolute_difference": differences,
        "metric": "group-balanced L1 of unstandardized per-opportunity rates; exploratory only",
    }
