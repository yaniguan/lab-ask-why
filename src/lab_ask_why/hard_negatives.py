"""Deterministic synthetic hard negatives for the stance verifier (issue #41).

Builds minimal-edit pairs from SciFact *train* rationales only, in the spirit
of MiniCheck (arXiv:2404.10774):

* ``numeric``: one numeric literal in a supporting rationale is changed.
* ``direction``: one direction word is flipped (increase/decrease, ...).
* ``negation``: a scoped negation is inserted or removed.
* ``entity_swap``: an entity anchor shared with the claim is replaced by an
  entity from another training rationale. The result no longer speaks about
  the claim's entity, so it is labeled ``NEI`` rather than ``CONTRADICT``.

``CONTRADICT`` edits (numeric, direction, negation) are only made when the
claim's rationale in that abstract is a single sentence, so no unedited gold
sentence is left in the context to keep supporting the claim, and only at an
edit site within ``ANCHOR_WINDOW`` tokens of a (crudely stemmed) claim content
token, so a clause the claim does not talk about is never flipped (#46).

Edits are balanced by label-preserving controls in equal number: synonym
paraphrases of the gold rationale (``SUPPORT``) and topic-adjacent
non-rationale sentences from the same abstract (``NEI``).

Any pair whose text (edited context or adjacent sentences) carries an entity anchor that also appears in a
forbidden text set (SciFact dev claims) is dropped. Nothing here reads an
eval-only corpus. The output is fully determined by the inputs and ``seed``.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

_ENTITY_RE = re.compile(r"\b(?:[A-Z]{2,}[A-Za-z0-9+-]*|[A-Za-z]+\d+[A-Za-z0-9+-]*|\d+[A-Za-z]+[0-9+-]*)\b")
_NUM_RE = re.compile(r"(?<![\w.\-])(\d+(?:\.\d+)?)(%?)(?![\w.\-]*[A-Za-z])")

DIRECTION_PAIRS: dict[str, str] = {
    "increase": "decrease", "increases": "decreases", "increased": "decreased", "increasing": "decreasing",
    "higher": "lower", "elevated": "reduced", "upregulated": "downregulated", "enhances": "reduces",
    "enhanced": "reduced", "promotes": "inhibits", "promoted": "inhibited", "activates": "inhibits",
    "activated": "inhibited", "improved": "worsened", "improves": "worsens", "more": "less",
    "greater": "smaller", "positively": "negatively", "positive": "negative", "gain": "loss",
    "induces": "suppresses", "induced": "suppressed", "stimulates": "inhibits", "accelerates": "slows",
}
_DIR_ALL = {**DIRECTION_PAIRS, **{v: k for k, v in DIRECTION_PAIRS.items()}}
_DIR_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _DIR_ALL), key=len, reverse=True)) + r")\b", re.IGNORECASE)

_NEG_REMOVALS: tuple[tuple[str, str], ...] = (
    (r"\bno significant\b", "a significant"),
    (r"\bnot significantly\b", "significantly"),
    (r"\b(did|does|do|was|were|is|are|could|can|may|has|have|had|would|will) not\b", r"\1"),
    (r"\bnot associated\b", "associated"),
)
_AUX_RE = re.compile(r"\b(is|are|was|were|did|does|do|can|could|may|might|has|have|had|will|would|should)\b(?! not\b)")

PARAPHRASES: dict[str, str] = {
    "significantly": "markedly", "patients": "subjects", "showed": "demonstrated", "demonstrated": "showed",
    "associated with": "linked to", "observed": "found", "results": "findings", "suggest": "indicate",
    "suggests": "indicates", "study": "analysis", "however": "nevertheless", "approximately": "about",
    "in addition": "additionally", "therefore": "thus", "revealed": "showed", "identified": "found",
}
_PARA_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, PARAPHRASES), key=len, reverse=True)) + r")\b", re.IGNORECASE)

EDIT_TYPES: tuple[str, ...] = ("numeric", "direction", "negation", "entity_swap")
EDIT_LABEL = {"numeric": "CONTRADICT", "direction": "CONTRADICT", "negation": "CONTRADICT", "entity_swap": "NEI"}
CONTRADICT_KINDS: tuple[str, ...] = tuple(k for k in EDIT_TYPES if EDIT_LABEL[k] == "CONTRADICT")
ANCHOR_WINDOW = 4

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_STOPWORDS = frozenset([
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "from",
    "by",
    "with",
    "without",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "do",
    "does",
    "did",
    "not",
    "no",
    "can",
    "could",
    "may",
    "might",
    "has",
    "have",
    "had",
    "will",
    "would",
    "should",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "their",
    "there",
    "than",
    "then",
    "which",
    "who",
    "whom",
    "whose",
    "what",
    "when",
    "where",
    "while",
    "also",
    "both",
    "either",
    "neither",
    "each",
    "such",
    "into",
    "onto",
    "over",
    "under",
    "between",
    "among",
    "after",
    "before",
    "during",
    "via",
    "per",
    "vs",
    "versus",
])
_SUFFIXES = ("ations", "ation", "ments", "ment", "ities", "ity", "ness", "ingly", "ing", "edly", "ed", "ies", "es",
             "s", "ly")


def _stem(token: str) -> str:
    t = token.lower()
    for suf in _SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            t = t[: -len(suf)]
            break
    return t[:6]


def claim_stems(claim: str) -> frozenset[str]:
    """Crude stems of the claim's content tokens (stopwords and tokens under 3 characters dropped)."""
    return frozenset(
        _stem(t) for t in _TOKEN_RE.findall(claim or "") if len(t) >= 3 and t.lower() not in _STOPWORDS
    )


def is_anchored(sentence: str, start: int, end: int, stems: frozenset[str], window: int = ANCHOR_WINDOW) -> bool:
    """True when a token within ``window`` tokens of ``sentence[start:end]`` shares a stem with ``stems``."""
    toks = list(_TOKEN_RE.finditer(sentence))
    hit = [i for i, m in enumerate(toks) if m.end() > start and m.start() < max(end, start + 1)]
    if not hit:
        hit = [sum(1 for m in toks if m.end() <= start)]
    lo, hi = max(0, hit[0] - window), min(len(toks), hit[-1] + window + 1)
    return any(
        _stem(m.group(0)) in stems
        for m in toks[lo:hi]
        if len(m.group(0)) >= 3 and m.group(0).lower() not in _STOPWORDS
    )


def _anchor_ok(sentence: str, start: int, end: int, claim: str | None, window: int) -> bool:
    return claim is None or is_anchored(sentence, start, end, claim_stems(claim), window)


def _match_case(src: str, repl: str) -> str:
    if src.isupper():
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def entities(text: str) -> set[str]:
    return {m.lower() for m in _ENTITY_RE.findall(text or "")}


_NAME_NUMBER_PREFIX = re.compile(
    r"(?:type|stage|grade|class|phase|chromosome|day|week|month|year|figure|table|group|step|level)\s*$",
    re.IGNORECASE,
)
_QUANTITY_NEXT = re.compile(
    r"\s*(?:-\s*)?(?:%|mg|g|kg|ml|l|mm|cm|kb|bp|nm|h|hr|hours?|min|minutes?|days?|weeks?|months?|years?|fold|times|"
    r"patients|participants|subjects|individuals|people|women|men|children|adults|mice|rats|cases|cells|samples|"
    r"studies|trials|events|deaths|genes|sites|per)\b",
    re.IGNORECASE,
)
# Numbers that set a condition rather than report a finding: time points ("at 12 weeks", "5 h before")
# and interval levels ("95% CI").
_TIME_NEXT = re.compile(r"\s*(?:-\s*)?(?:h|hr|hours?|min|minutes?|days?|weeks?|months?|years?)\b", re.IGNORECASE)
_CI_NEXT = re.compile(r"\s*(?:CI|confidence|credible|prediction interval)\b", re.IGNORECASE)
# "more than 500 hours" is a bound on a quantity, not a direction of effect.
_QUANTIFIER_NEXT = re.compile(r"\s+than\s+(?:\d|one|two|three|four|five|six|seven|eight|nine|ten|half)", re.IGNORECASE)
_SWAP_ENTITY_RE = re.compile(r"^[A-Z][A-Za-z0-9-]*[A-Z0-9][A-Za-z0-9-]*$")


def numeric_edit(sentence: str, claim: str | None = None, *, window: int = ANCHOR_WINDOW) -> str | None:
    """Change the first standalone numeric literal.

    Only quantities are edited (percentages, decimals, or numbers followed by
    a unit or count noun). Skips p-value-like decimals in (0, 1), years, and
    numbers that name something (``type 1``, ``stage 2``, ``day 3``...),
    time points (``12 weeks``, ``5 h``) and interval levels (``95% CI``). With
    ``claim``, only numbers within ``window`` tokens of a claim content token
    are edited.
    """
    for m in _NUM_RE.finditer(sentence):
        raw, pct = m.group(1), m.group(2)
        if _NAME_NUMBER_PREFIX.search(sentence[: m.start(1)]):
            continue
        # Only quantities: a percentage, a decimal, or a number followed by a unit or count noun.
        if not (pct or "." in raw or _QUANTITY_NEXT.match(sentence, m.end(2))):
            continue
        if _TIME_NEXT.match(sentence, m.end(2)) or _CI_NEXT.match(sentence, m.end(2)):
            continue
        v = float(raw)
        if 0.0 < v < 1.0 or (not pct and "." not in raw and 1900 <= v <= 2100):
            continue
        if "." in raw:
            dec = len(raw.split(".")[1])
            new = f"{(v * 3.0 if v < 10 else v / 3.0):.{dec}f}"
        else:
            iv = int(raw)
            new = str(iv * 3 + 1 if iv < 10 else max(1, iv // 3))
        if new == raw or not _anchor_ok(sentence, m.start(1), m.end(1), claim, window):
            continue
        return sentence[: m.start(1)] + new + sentence[m.end(1):]
    return None


def direction_edit(sentence: str, claim: str | None = None, *, window: int = ANCHOR_WINDOW) -> str | None:
    """Flip the first direction word (anchored to ``claim`` when given)."""
    for m in _DIR_RE.finditer(sentence):
        if _QUANTIFIER_NEXT.match(sentence, m.end(1)) or not _anchor_ok(sentence, m.start(1), m.end(1), claim, window):
            continue
        w = m.group(1)
        return sentence[: m.start(1)] + _match_case(w, _DIR_ALL[w.lower()]) + sentence[m.end(1):]
    return None


def negation_edit(sentence: str, claim: str | None = None, *, window: int = ANCHOR_WINDOW) -> str | None:
    """Remove the first scoped negation, else negate the first auxiliary (anchored to ``claim`` when given)."""
    for pat, rep in _NEG_REMOVALS:
        for m in re.finditer(pat, sentence, flags=re.IGNORECASE):
            if _anchor_ok(sentence, m.start(), m.end(), claim, window):
                return sentence[: m.start()] + m.expand(rep) + sentence[m.end():]
    for m in _AUX_RE.finditer(sentence):
        if _anchor_ok(sentence, m.start(1), m.end(1), claim, window):
            return sentence[: m.end(1)] + " not" + sentence[m.end(1):]
    return None


def paraphrase_control(sentence: str) -> str | None:
    if not _PARA_RE.search(sentence):
        return None
    return _PARA_RE.sub(lambda m: _match_case(m.group(1), PARAPHRASES[m.group(1).lower()]), sentence)


def _stable_key(*parts: Any) -> str:
    return hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HardNegativePair:
    claim_id: str
    claim: str
    title: str
    sentences: tuple[str, ...]
    label: str  # SUPPORT / CONTRADICT / NEI
    kind: str  # one of EDIT_TYPES, "paraphrase" or "noinfo_adjacent"
    doc_id: str
    original: str = ""
    edited: str = ""

    @property
    def is_edit(self) -> bool:
        return self.kind in EDIT_TYPES

    @property
    def context(self) -> str:
        return " ".join(self.sentences)


@dataclass
class HardNegativeSet:
    pairs: list[HardNegativePair]
    stats: dict[str, Any] = field(default_factory=dict)


def _gold_support_rationales(claims: Sequence[Mapping[str, Any]], corpus: Mapping[Any, Mapping[str, Any]]):
    def resolve(did: Any) -> Mapping[str, Any] | None:
        for k in (did, str(did)):
            if k in corpus:
                return corpus[k]
        try:
            return corpus.get(int(did))  # type: ignore[call-overload]
        except (TypeError, ValueError):
            return None

    for c in claims:
        for did, sets in (c.get("evidence") or {}).items():
            doc = resolve(did)
            if doc is None:
                continue
            sets = [e for e in (sets if isinstance(sets, Sequence) else ()) if isinstance(e, Mapping)]
            if not sets or any(str(e.get("label", "")).upper() == "CONTRADICT" for e in sets):
                continue
            sents = [str(s) for s in doc.get("abstract", ())]
            gold = sorted({int(i) for e in sets for i in (e.get("sentences") or ()) if 0 <= int(i) < len(sents)})
            if gold:
                yield str(c.get("id")), str(c["claim"]), str(did), str(doc.get("title", "")), sents, gold


def generate_hard_negatives(
    claims: Sequence[Mapping[str, Any]],
    corpus: Mapping[Any, Mapping[str, Any]],
    *,
    forbidden_texts: Iterable[str] = (),
    max_edits: int | None = None,
    seed: int = 0,
) -> HardNegativeSet:
    """Generate balanced minimal-edit negatives and controls from ``claims`` (train only)."""
    forbidden = set().union(*(entities(t) for t in forbidden_texts)) if forbidden_texts else set()
    rows = list(_gold_support_rationales(claims, corpus))
    ent_pool = sorted(
        {
            m
            for *_, sents, gold in rows
            for gi in gold
            for m in _ENTITY_RE.findall(sents[gi])
            if _SWAP_ENTITY_RE.match(m) and 3 <= len(m) <= 10 and m.lower() not in forbidden
        }
    )
    by_kind: dict[str, list[HardNegativePair]] = {k: [] for k in (*EDIT_TYPES, "paraphrase", "noinfo_adjacent")}
    dropped = Counter()
    skipped_multi_sentence = 0
    for cid, claim, did, title, sents, gold in rows:
        ctx = [sents[i] for i in gold[:3]]
        claim_ents = entities(claim)
        # A CONTRADICT label is only valid if no unedited gold sentence is left to support the claim.
        single_rationale = len(gold) == 1
        skipped_multi_sentence += int(not single_rationale)
        for kind in (*EDIT_TYPES, "paraphrase"):
            if kind in CONTRADICT_KINDS and not single_rationale:
                continue
            for pos, sent in enumerate(ctx):
                base_ctx = list(ctx)
                if kind == "numeric":
                    new = numeric_edit(sent, claim)
                elif kind == "direction":
                    new = direction_edit(sent, claim)
                elif kind == "negation":
                    new = negation_edit(sent, claim)
                elif kind == "paraphrase":
                    new = paraphrase_control(sent)
                else:
                    shared = sorted(
                        m for m in set(_ENTITY_RE.findall(sent))
                        if m.lower() in claim_ents and _SWAP_ENTITY_RE.match(m) and len(m) >= 3
                    )
                    new = None
                    if shared and ent_pool:
                        target = shared[0]
                        options = [e for e in ent_pool if e.lower() not in claim_ents and e.lower() != target.lower()]
                        if options:
                            pick = options[int(_stable_key(seed, cid, did, target), 16) % len(options)]
                            # Replace every mention in the whole context so no copy of the claim entity is left.
                            pat = r"(?<![\w-])" + re.escape(target) + r"(?![\w-])"
                            new = re.sub(pat, pick, sent)
                            base_ctx = [re.sub(pat, pick, c) for c in ctx]
                if not new or new == sent:
                    continue
                new_ctx = tuple(base_ctx[:pos] + [new] + base_ctx[pos + 1:])
                if entities(" ".join(new_ctx)) & forbidden:
                    dropped[kind] += 1
                    break
                label = EDIT_LABEL.get(kind, "SUPPORT")
                by_kind[kind].append(HardNegativePair(cid, claim, title, new_ctx, label, kind, did, sent, new))
                break
        others = [s for i, s in enumerate(sents) if i not in set(gold)]
        if others:
            j = int(_stable_key(seed, "noinfo", cid, did), 16) % len(others)
            adj = tuple(others[j: j + 2])
            if entities(" ".join(adj)) & forbidden:
                dropped["noinfo_adjacent"] += 1
            else:
                by_kind["noinfo_adjacent"].append(HardNegativePair(cid, claim, title, adj, "NEI", "noinfo_adjacent", did))
    for k in by_kind:
        by_kind[k].sort(key=lambda p: _stable_key(seed, p.kind, p.claim_id, p.doc_id))
    # Round-robin over edit types up to the budget, then controls in equal number.
    budget = sum(len(by_kind[k]) for k in EDIT_TYPES) if max_edits is None else int(max_edits)
    edits: list[HardNegativePair] = []
    positions = {k: 0 for k in EDIT_TYPES}
    while len(edits) < budget and any(positions[k] < len(by_kind[k]) for k in EDIT_TYPES):
        for k in EDIT_TYPES:
            if len(edits) < budget and positions[k] < len(by_kind[k]):
                edits.append(by_kind[k][positions[k]])
                positions[k] += 1
    n_para = min(len(by_kind["paraphrase"]), len(edits) // 2)
    n_noinfo = min(len(by_kind["noinfo_adjacent"]), len(edits) - n_para)
    controls = by_kind["paraphrase"][:n_para] + by_kind["noinfo_adjacent"][:n_noinfo]
    pairs = edits + controls
    stats = {
        "n_source_support_rationales": len(rows),
        "available_by_kind": {k: len(v) for k, v in by_kind.items()},
        "selected_by_kind": dict(Counter(p.kind for p in pairs)),
        "selected_by_label": dict(Counter(p.label for p in pairs)),
        "dropped_for_forbidden_entities": dict(dropped),
        "multi_sentence_rationales_without_contradict_edits": skipped_multi_sentence,
        "contradict_label_audit": audit_contradict_labels(pairs, claims, corpus),
        "n_forbidden_entities": len(forbidden),
        "n_edits": len(edits),
        "n_controls": len(controls),
    }
    return HardNegativeSet(pairs, stats)


def audit_contradict_labels(
    pairs: Sequence[HardNegativePair],
    claims: Sequence[Mapping[str, Any]],
    corpus: Mapping[Any, Mapping[str, Any]],
    *,
    window: int = ANCHOR_WINDOW,
) -> dict[str, dict[str, int]]:
    """Per CONTRADICT kind: how many edits leave an unedited gold sentence in the context, and how many
    edit sites have no claim content token (stemmed) within ``window`` tokens."""
    gold_by_pair = {
        (cid, did): {sents[i] for i in gold} for cid, _, did, _, sents, gold in _gold_support_rationales(claims, corpus)
    }
    out: dict[str, dict[str, int]] = {}
    for p in pairs:
        if p.label != "CONTRADICT":
            continue
        row = out.setdefault(p.kind, {"n": 0, "unedited_gold_sentence_in_context": 0, "edit_not_near_claim": 0})
        row["n"] += 1
        gold_texts = gold_by_pair.get((p.claim_id, p.doc_id), set())
        row["unedited_gold_sentence_in_context"] += int(any(s in gold_texts for s in p.sentences))
        start = len(os.path.commonprefix([p.original, p.edited]))
        end = start + max(1, len(p.original) - start - len(os.path.commonprefix([p.original[::-1], p.edited[::-1]])))
        row["edit_not_near_claim"] += int(not is_anchored(p.original, start, end, claim_stems(p.claim), window))
    return out


__all__ = [
    "ANCHOR_WINDOW",
    "CONTRADICT_KINDS",
    "DIRECTION_PAIRS",
    "EDIT_TYPES",
    "HardNegativePair",
    "HardNegativeSet",
    "audit_contradict_labels",
    "claim_stems",
    "direction_edit",
    "entities",
    "generate_hard_negatives",
    "is_anchored",
    "negation_edit",
    "numeric_edit",
    "paraphrase_control",
]
