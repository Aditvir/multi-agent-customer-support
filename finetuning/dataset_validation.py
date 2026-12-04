"""
Validation, de-duplication and splitting for the v2 annotated dataset
(finetuning/generate_dataset_v2.py).

Everything here is a plain function over plain dicts, with no network or model dependency,
so it is fully unit-testable (tests/unit/test_dataset_v2.py) independent of whichever LLM
generated the data.

Two severities, deliberately separate:
  - errors:   the entry is wrong enough to discard automatically (wrong language, an
              invented number, claiming a real order doesn't exist during an outage, ...).
  - warnings: the entry might be fine but deserves a human look. These are over-sampled into
              the human-review file (review_sample.csv) rather than silently dropped.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass, field

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEVANAGARI_CHAR_RE = re.compile(r"[ऀ-ॿ]")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_NUMBER_RE = re.compile(r"\d+")
_MARKDOWN_RE = re.compile(r"(\*\*|__|`|^\s{0,3}#{1,6}\s)", re.MULTILINE)

MIN_ANSWER_CHARS = 25
MAX_ANSWER_CHARS = 1000

# Phrases that mean the model is talking about its own instructions instead of to the customer.
_LEAK_ERRORS = ("system prompt",)
_LEAK_WARNINGS = (
    "the information provided to me",
    "the context provided",
    "provided context",
    "as per my instructions",
    "i was instructed",
)

_ORDER_NOT_FOUND_ACK_RE = re.compile(
    r"(couldn'?t|could not|can'?t|cannot|unable to|don'?t|do not|not able to|no)\b.{0,50}"
    r"\b(find|locate|see|match|record)|not (found|in our records)|double[- ]?check|"
    r"re-?check|verify the (order )?(id|number)",
    re.IGNORECASE | re.DOTALL,
)
_CLAIMS_ORDER_MISSING_RE = re.compile(
    r"(doesn'?t|does not|no such|not)\b.{0,25}\bexist|couldn'?t find (that|the|this) order|"
    r"no (order|record) (found|exists)",
    re.IGNORECASE | re.DOTALL,
)
_ASKS_FOR_ORDER_ID_RE = re.compile(
    r"order\s*(id|number|no\b)|ऑर्डर\s*(आईडी|नंबर|संख्या|id)", re.IGNORECASE
)
_APOLOGY_RE = re.compile(
    r"sorry|apolog|understand|frustrat|inconvenien|regret|unfortunate|खेद|माफ़|माफ|क्षमा|असुविधा",
    re.IGNORECASE,
)

# "your order is/has been/is marked as <status>": a claim about THIS order's current status.
# Conditionals ("once it is delivered", "if it has been shipped") are excluded below.
_STATUS_CLAIM_RE = re.compile(
    r"\b(?:order|it|shipment|package|status)\b[^.\n,;]{0,40}?"
    r"\b(is|has(?:\s+(?:already|now|just))?\s+been|was|marked(?:\s+as)?|shows?(?:\s+as)?)\s+"
    r"(?:still\s+|currently\s+|already\s+)?(?:in\s+)?[\"\u201c\u2018']?"
    # "placed on 2026-08-03" is the order date, not a status
    r"(placed(?!\s+(?:on|at)\b)|shipped|delayed|delivered|cancell?ed|transit)\b",
    re.IGNORECASE,
)
_CONDITIONAL_RE = re.compile(r"\b(?:if|once|when|after|before|until|unless|whether|in case)\b[^.\n]*$", re.IGNORECASE)


def contradicts_order_status(answer: str, actual_status: str) -> bool:
    """True if the reply states a status for the order that the order data does not support."""
    compatible = {actual_status}
    if actual_status in ("shipped", "delayed"):
        compatible |= {"shipped", "transit"}      # a delayed parcel has normally been shipped
    if actual_status == "delivered":
        compatible.add("shipped")                 # a delivered parcel was certainly shipped
    for match in _STATUS_CLAIM_RE.finditer(answer):
        if _CONDITIONAL_RE.search(answer[: match.start()]):
            continue
        verb = match.group(1).lower()
        claimed = match.group(2).lower().replace("canceled", "cancelled")
        past = verb.startswith(("was", "has"))
        # history, not current status: every order "was placed"; a delivered one may "have been delayed"
        if past and (claimed == "placed" or (claimed == "delayed" and actual_status == "delivered")):
            continue
        if claimed not in compatible:
            return True
    return False


ORDER_RELEVANT_INTENTS = {"refund", "delay", "cancellation", "wrong_item", "order_status"}


def devanagari_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are Devanagari. 0.0 for text with no letters."""
    letters = _LETTER_RE.findall(text)
    if not letters:
        return 0.0
    return sum(1 for ch in letters if _DEVANAGARI_CHAR_RE.match(ch)) / len(letters)


def numbers_in(text: str) -> set[int]:
    """Every digit sequence in `text` as an int, treating Devanagari digits as ASCII."""
    return {int(m) for m in _NUMBER_RE.findall(text.translate(_DEVANAGARI_DIGITS))}


@dataclass
class Verdict:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_entry(entry: dict) -> Verdict:
    """Checks one fully-assembled entry (needs: answer, detected_language, action_mode,
    intent, pipeline_sentiment, and `messages` = [system, user, assistant])."""
    v = Verdict()
    answer = (entry.get("answer") or "").strip()
    user_prompt = entry["messages"][1]["content"]
    is_hindi = entry["detected_language"] == "hi"

    # --- shape ---
    if len(answer) < MIN_ANSWER_CHARS:
        v.errors.append("too_short")
    if len(answer) > MAX_ANSWER_CHARS:
        v.errors.append("too_long")
    if _MARKDOWN_RE.search(answer):
        v.errors.append("markdown_in_plain_text_reply")
    lowered = answer.lower()
    if any(p in lowered for p in _LEAK_ERRORS):
        v.errors.append("leaks_system_prompt")
    if any(p in lowered for p in _LEAK_WARNINGS):
        v.warnings.append("talks_about_its_instructions")

    # --- language ---
    ratio = devanagari_ratio(answer)
    if is_hindi and ratio < 0.5:
        v.errors.append("expected_hindi_got_other")
    if not is_hindi and ratio > 0.1:
        v.errors.append("expected_english_got_devanagari")

    # --- groundedness: no number may appear that isn't in the prompt the model was given ---
    invented = numbers_in(answer) - numbers_in(user_prompt)
    if invented:
        v.errors.append("ungrounded_number:" + ",".join(str(n) for n in sorted(invented)[:5]))

    # --- order-handling behaviour, per action mode (English replies; Hindi goes to review) ---
    mode = entry["action_mode"]
    if not is_hindi:
        if mode == "order_not_found" and not _ORDER_NOT_FOUND_ACK_RE.search(answer):
            v.errors.append("order_not_found_not_acknowledged")
        if mode == "lookup_unavailable":
            if _CLAIMS_ORDER_MISSING_RE.search(answer):
                v.errors.append("claims_order_missing_during_outage")
            if not _APOLOGY_RE.search(answer):
                v.warnings.append("no_apology_during_outage")
        if (
            mode == "no_order_id"
            and entry["intent"] in ORDER_RELEVANT_INTENTS
            and not _ASKS_FOR_ORDER_ID_RE.search(answer)
        ):
            v.warnings.append("did_not_ask_for_order_id")
        if mode == "order_found":
            facts = entry.get("order_facts") or {}
            mentions_something = any(
                str(facts.get(k, "")).lower() in lowered
                for k in ("order_id", "product_name", "status")
                if facts.get(k)
            )
            if not mentions_something:
                v.warnings.append("ignores_order_details")
            if facts.get("status") and contradicts_order_status(answer, facts["status"]):
                v.warnings.append("states_a_different_order_status")
        if entry["pipeline_sentiment"] == "negative" and not _APOLOGY_RE.search(answer):
            v.warnings.append("missing_empathy_for_negative_sentiment")
    elif mode in ("order_not_found", "lookup_unavailable"):
        v.warnings.append("hindi_order_edge_case_needs_human_check")

    return v


# --------------------------------------------------------------------------------------
# Near-duplicate detection and splitting
# --------------------------------------------------------------------------------------


def _similarity_matrix(texts: list[str]):
    """Cosine similarity over character n-grams. Character (not word) n-grams so it behaves
    the same on English, Devanagari and typo-ridden Hinglish without a tokenizer."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    matrix = vectorizer.fit_transform(texts)
    return (matrix @ matrix.T).tocsr()


def drop_near_duplicates(
    entries: list[dict], threshold: float = 0.85, key: str = "query"
) -> tuple[list[dict], list[int]]:
    """Greedy: keep an entry unless it is >= `threshold` similar to one already kept.
    Returns (kept, dropped_ids)."""
    if not entries:
        return [], []
    sims = _similarity_matrix([e[key] for e in entries])
    kept: set[int] = set()
    dropped: list[int] = []
    for i, entry in enumerate(entries):
        row = sims.getrow(i)
        if any(j in kept and value >= threshold for j, value in zip(row.indices, row.data)):
            dropped.append(entry["id"])
        else:
            kept.add(i)
    return [entries[i] for i in sorted(kept)], dropped


def stratified_split(
    entries: list[dict],
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Random split stratified by (intent, language_style) so every split sees every intent
    and every language style in roughly the dataset's own proportions."""
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for e in entries:
        strata[(e["intent"], e["language_style"])].append(e)

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for key in sorted(strata):
        group = strata[key][:]
        rng.shuffle(group)
        n = len(group)
        n_val = round(n * fractions[1])
        n_test = round(n * fractions[2])
        # tiny strata (n < 5): keep everything in train rather than a one-item test split
        if n < 5:
            n_val = n_test = 0
        splits["test"].extend(group[:n_test])
        splits["validation"].extend(group[n_test : n_test + n_val])
        splits["train"].extend(group[n_test + n_val :])
    for name in splits:
        rng.shuffle(splits[name])
    return splits


def enforce_held_out(
    splits: dict[str, list[dict]], threshold: float = 0.6, key: str = "query"
) -> tuple[dict[str, list[dict]], dict]:
    """Drops any validation/test entry that is >= `threshold` similar to some training entry,
    so those splits are genuinely held out rather than paraphrases of training rows. (The v1
    dataset failed exactly this: 5 templates per intent, shared across all three splits.)

    Returns (cleaned_splits, report) where report has, per held-out split, how many entries
    were dropped and the mean/max nearest-train similarity of those that remain."""
    train = splits["train"]
    report: dict = {}
    cleaned = {"train": train}
    if not train:
        return splits, report

    from sklearn.feature_extraction.text import TfidfVectorizer

    all_texts = [e[key] for s in splits.values() for e in s]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    vectorizer.fit(all_texts)
    train_matrix = vectorizer.transform([e[key] for e in train])

    for name in ("validation", "test"):
        held = splits[name]
        if not held:
            cleaned[name] = []
            report[name] = {"kept": 0, "dropped_too_similar_to_train": 0}
            continue
        held_matrix = vectorizer.transform([e[key] for e in held])
        nearest = (held_matrix @ train_matrix.T).max(axis=1).toarray().ravel()
        kept = [e for e, sim in zip(held, nearest) if sim < threshold]
        kept_sims = [float(s) for s in nearest if s < threshold]
        cleaned[name] = kept
        report[name] = {
            "kept": len(kept),
            "dropped_too_similar_to_train": len(held) - len(kept),
            "mean_nearest_train_similarity": round(sum(kept_sims) / len(kept_sims), 3)
            if kept_sims
            else None,
            "max_nearest_train_similarity": round(max(kept_sims), 3) if kept_sims else None,
        }
    return cleaned, report


def pick_review_sample(entries: list[dict], n: int = 100, seed: int = 7) -> list[dict]:
    """Chooses the entries a human should read. Priority: entries the automatic checks
    warned about, then Hindi (the checks are weakest there), then a random fill that is
    balanced across intents."""
    rng = random.Random(seed)
    chosen: dict[int, dict] = {}

    def take(pool: list[dict], limit: int) -> None:
        pool = pool[:]
        rng.shuffle(pool)
        for e in pool:
            if len(chosen) >= n or limit <= 0:
                return
            if e["id"] not in chosen:
                chosen[e["id"]] = e
                limit -= 1

    take([e for e in entries if e.get("warnings")], limit=n // 4)
    take([e for e in entries if e["detected_language"] == "hi"], limit=n // 5)

    by_intent: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        if e["id"] not in chosen:
            by_intent[e["intent"]].append(e)
    for pool in by_intent.values():
        rng.shuffle(pool)
    while len(chosen) < n and any(by_intent.values()):
        for intent in sorted(by_intent):
            if by_intent[intent] and len(chosen) < n:
                e = by_intent[intent].pop()
                chosen[e["id"]] = e
    return list(chosen.values())
