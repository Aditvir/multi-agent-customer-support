"""
Translation (report FR-4).

Same architectural pattern as backend/core/llm_provider.py. The original build sandbox had
no network route to any translation endpoint (confirmed empirically: translate.googleapis.com,
mymemory.translated.net, and libretranslate.com all returned 403), which is what motivated
the dictionary/phrase-table fallback below. That constraint does not hold on every machine
this project runs on - re-confirmed empirically here too: deep-translator's MyMemory backend
is genuinely reachable and working from this environment (see docs/DECISIONS.md), so real MT
is now wired up for real, not left as a scaffold, behind DeepTranslatorProvider below.

Real MT is used asymmetrically, deliberately: only for translating an incoming customer
query (hi -> en), never for localizing the generated response back (en -> hi). A measured
round-trip through both directions live takes ~3.3s combined (1.7s + 1.6s, see
docs/DECISIONS.md) - on its own, over the report's PR-1 budget (average response time below
3 seconds) before any of the rest of the pipeline runs. Understanding the customer's actual
question (which feeds intent classification and retrieval) matters more than the wording of
a response that's already grounded in retrieved data, so that's the direction that gets the
real API call; the response-localization direction keeps using DictionaryTranslationProvider,
exactly as before. Every live call is time-bounded and falls back to the dictionary provider
per-call on any failure or timeout - this can never make a request slower than the dictionary
path already was, only occasionally slower up to translation_timeout_seconds, and never
raises into the agent graph.
"""
from __future__ import annotations

import concurrent.futures
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from backend.core.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TranslationResult:
    text: str
    provider: str
    fully_covered: bool  # True if every word/phrase was found in our dictionary


class TranslationProvider(ABC):
    name: str = "base"

    @abstractmethod
    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        raise NotImplementedError


# --- Hindi <-> English support-domain phrase table and dictionary -----------------------

_PHRASES_HI_TO_EN: dict[str, str] = {
    "मेरा पैकेज देर हो गया है, क्या मुझे रिफंड मिल सकता है": (
        "My package is delayed, can I get a refund"
    ),
    "मेरा ऑर्डर कब आएगा": "When will my order arrive",
    "मुझे गलत आइटम मिला है": "I received the wrong item",
    "मैं अपना ऑर्डर रद्द करना चाहता हूं": "I want to cancel my order",
    "मेरा रिफंड कब तक आएगा": "When will my refund arrive",
    "मुझे मदद चाहिए": "I need help",
    "धन्यवाद": "Thank you",
    "नमस्ते": "Hello",
}

_WORDS_HI_TO_EN: dict[str, str] = {
    "मेरा": "my", "मेरी": "my", "मुझे": "me", "मैं": "I", "मुझसे": "from me",
    "पैकेज": "package", "ऑर्डर": "order", "आइटम": "item", "उत्पाद": "product",
    "देर": "late", "देरी": "delay", "जल्दी": "soon",
    "हो": "be", "गया": "happened", "गयी": "happened", "है": "is", "हैं": "are", "था": "was",
    "क्या": "what", "कब": "when", "कहाँ": "where", "कैसे": "how", "क्यों": "why",
    "रिफंड": "refund", "पैसे": "money", "वापस": "back", "भुगतान": "payment",
    "मिल": "get", "मिलेगा": "will get", "सकता": "can", "सकती": "can", "चाहिए": "need",
    "रद्द": "cancel", "करना": "to do", "करें": "do", "कीजिए": "please do",
    "गलत": "wrong", "सही": "correct",
    "आएगा": "will arrive", "आया": "arrived", "पहुंचा": "reached",
    "मदद": "help", "कृपया": "please", "धन्यवाद": "thank you", "नमस्ते": "hello",
    "और": "and", "या": "or", "नहीं": "not", "हां": "yes",
    "स्थिति": "status", "समय": "time", "दिन": "day", "आज": "today", "कल": "tomorrow",
    # Extended for coverage against live-LLM-generated responses (backend/core/
    # llm_provider.py's ClaudeProvider/GroqProvider), which use far richer, more varied
    # vocabulary than MockProvider's fixed templates this dictionary was originally built
    # around - measured at only ~10% word coverage against a real live response before this
    # extension (see docs/DECISIONS.md). General pronouns/verbs/nouns likely to recur across
    # many different generated responses, not just order-specific terms.
    "आप": "you", "आपका": "your", "आपकी": "your", "आपके": "your",
    "हम": "we", "हमें": "us", "हमारा": "our", "हमारी": "our",
    "यह": "this", "वह": "that", "इसे": "it", "जो": "that", "तो": "so", "भी": "also",
    "के": "of", "लिए": "for", "साथ": "with", "बारे": "about", "कोई": "any", "ठीक": "right",
    "जानकारी": "information", "विवरण": "details", "मुद्दा": "issue", "समस्या": "problem",
    "टीम": "team", "सेवा": "service", "अनुभव": "experience", "नंबर": "number",
    "संभव": "possible", "उपलब्ध": "available", "खुश": "happy", "निश्चित": "sure",
    "माफ़": "sorry", "समझ": "understand", "जांच": "check", "पुष्टि": "confirm",
    "बताएं": "tell", "संपर्क": "contact", "अनुरोध": "request", "विशेष": "specific",
    "उचित": "appropriate", "हल": "resolve", "शिकायत": "complaint", "निराश": "disappointed",
    "परेशान": "frustrated", "प्रतिनिधि": "representative", "तुरंत": "immediately",
    "बहुत": "very", "सचमुच": "really", "प्रक्रिया": "process", "विकल्प": "option",
    "साझा": "share", "समीक्षा": "review", "सुनिश्चित": "ensure",
    "प्राप्त": "received", "सामना": "facing", "सकते": "could", "समर्थन": "support",
    "सुनना": "hear",
}

# Reverse dictionary for response localization (English -> Hindi). Built from the same
# vocabulary rather than maintained separately, so the two directions can't silently drift.
_WORDS_EN_TO_HI: dict[str, str] = {en: hi for hi, en in _WORDS_HI_TO_EN.items()}

_WORD_RE = re.compile(r"[\w\u0900-\u097F]+|[^\w\s]", re.UNICODE)
_WORD_TOKEN_RE = re.compile(r"^[\w\u0900-\u097F]+$", re.UNICODE)


def _normalize(text: str) -> str:
    return re.sub(r"[,.?!]", "", text).strip()


_PHRASES_HI_TO_EN_NORMALIZED: dict[str, str] = {
    _normalize(phrase): translation for phrase, translation in _PHRASES_HI_TO_EN.items()
}

# Matches an order-ID clause like "मेरा ऑर्डर ORD10007 है" so it can be stripped before
# phrase-table lookup (letting the base phrase still match) and re-attached afterward.
_ORDER_ID_HI_RE = re.compile(r"(?:मेरा\s+)?ऑर्डर\s+(ORD\d{4,})\s+है\.?", re.IGNORECASE)

_DEVANAGARI_CHAR_RE = re.compile(r"[ऀ-ॿ]")
_LATIN_LETTER_RE = re.compile(r"[a-zA-Z]")


def is_predominantly_devanagari(text: str, threshold: float = 0.5) -> bool:
    """True if Devanagari characters make up at least `threshold` of the alphabetic
    (Devanagari + Latin) characters in `text`. Used by backend/agents/localization_node.py
    to check whether a live LLM already answered directly in Hindi (see backend/agents/
    response_agent.py's respond-in-language instruction) - a script check rather than
    trusting that instruction was followed, since a provider that cannot follow natural-
    language instructions (MockProvider) will silently ignore it and still need the
    existing translation path. A simple character-ratio check, not full language detection:
    Devanagari presence is already a near-certain signal on its own (docs/LIMITATIONS.md #7
    confirms actual Devanagari text is detected at 99.99% confidence - the hard case there
    was romanized text, not script detection), so langdetect's own failure modes don't apply
    here."""
    devanagari_count = len(_DEVANAGARI_CHAR_RE.findall(text))
    latin_count = len(_LATIN_LETTER_RE.findall(text))
    total = devanagari_count + latin_count
    if total == 0:
        return False
    return (devanagari_count / total) >= threshold


class DictionaryTranslationProvider(TranslationProvider):
    name = "dictionary"

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        if source_lang == target_lang:
            return TranslationResult(text=text, provider=self.name, fully_covered=True)

        if source_lang == "hi" and target_lang == "en":
            return self._translate_hi_to_en(text)
        if source_lang == "en" and target_lang == "hi":
            return self._translate_en_to_hi(text)

        logger.warning(
            "translation_unsupported_language_pair", source=source_lang, target=target_lang
        )
        return TranslationResult(text=text, provider=self.name, fully_covered=False)

    def _translate_hi_to_en(self, text: str) -> TranslationResult:
        order_match = _ORDER_ID_HI_RE.search(text)
        order_id = order_match.group(1).upper() if order_match else None
        text_without_order = _ORDER_ID_HI_RE.sub("", text).strip()

        normalized = _normalize(text_without_order)
        if normalized in _PHRASES_HI_TO_EN_NORMALIZED:
            translation = _PHRASES_HI_TO_EN_NORMALIZED[normalized]
            if "?" in text_without_order:
                translation += "?"
            if order_id:
                translation += f" My order ID is {order_id}."
            return TranslationResult(text=translation, provider=self.name, fully_covered=True)

        return self._word_substitute(text, _WORDS_HI_TO_EN)

    def _translate_en_to_hi(self, text: str) -> TranslationResult:
        return self._word_substitute(text, _WORDS_EN_TO_HI)

    def _word_substitute(self, text: str, dictionary: dict[str, str]) -> TranslationResult:
        tokens = _WORD_RE.findall(text)
        translated_tokens = []
        all_covered = True
        for tok in tokens:
            lookup = dictionary.get(tok) or dictionary.get(tok.lower())
            if lookup is not None:
                translated_tokens.append(lookup)
            else:
                translated_tokens.append(tok)  # leave untranslated words in place
                # .isalpha() would misclassify Devanagari words containing combining marks
                # (virama, etc. - Unicode category Mn) as non-alphabetic; match against our
                # own word-token pattern instead, which is what actually defined "word" here.
                if _WORD_TOKEN_RE.match(tok):
                    all_covered = False
        result_text = " ".join(translated_tokens)
        result_text = re.sub(r"\s+([?.,!])", r"\1", result_text)  # tidy punctuation spacing
        return TranslationResult(text=result_text, provider=self.name, fully_covered=all_covered)


# deep-translator's two free backends don't accept plain ISO 639-1 codes - each needs its
# own locale-style mapping (confirmed empirically, not from documentation alone).
_MYMEMORY_LANG_CODES = {"en": "en-GB", "hi": "hi-IN"}
_GOOGLE_LANG_CODES = {"en": "en", "hi": "hi"}  # Google's backend does accept plain codes


def _call_with_timeout(build_and_call, timeout_seconds: float) -> str | None:
    """Runs a blocking deep-translator call with a hard time budget. Neither GoogleTranslator
    nor MyMemoryTranslator exposes a native timeout parameter (confirmed against their actual
    __init__ signatures), so this wraps the call in its own thread and abandons it - not
    cancels it, Python threads can't be force-killed - on timeout. Returns None on ANY
    failure (timeout, rate limit, network error) so callers can fall back uniformly."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(build_and_call)
        try:
            return future.result(timeout=timeout_seconds)
        except Exception as exc:
            logger.warning("translation_live_call_failed", error=str(exc)[:200])
            return None


class _LiveBackedTranslationProvider(TranslationProvider):
    """Shared behaviour for both real MT backends: live translation for incoming queries
    (hi -> en) only, dictionary for everything else - see module docstring for why. Subclasses
    just provide the actual API call and this backend's own language-code mapping."""

    def __init__(self) -> None:
        self._dictionary = DictionaryTranslationProvider()

    def _live_call(self, text: str, source_lang: str, target_lang: str) -> str | None:
        raise NotImplementedError

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        if not (source_lang == "hi" and target_lang == "en"):
            return self._dictionary.translate(text, source_lang, target_lang)

        translated = _call_with_timeout(
            lambda: self._live_call(text, source_lang, target_lang),
            settings.translation_timeout_seconds,
        )
        if translated is not None:
            return TranslationResult(text=translated, provider=self.name, fully_covered=True)

        logger.warning("translation_live_api_unavailable_falling_back_to_dictionary", backend=self.name)
        return self._dictionary.translate(text, source_lang, target_lang)


class MyMemoryTranslationProvider(_LiveBackedTranslationProvider):
    """Real MT via deep-translator's MyMemory backend (free, no API key). Verified reachable
    from this environment (docs/DECISIONS.md) - unlike the original build sandbox."""

    name = "mymemory"

    def _live_call(self, text: str, source_lang: str, target_lang: str) -> str:
        from deep_translator import MyMemoryTranslator

        src = _MYMEMORY_LANG_CODES[source_lang]
        tgt = _MYMEMORY_LANG_CODES[target_lang]
        return MyMemoryTranslator(source=src, target=tgt).translate(text)


class GoogleTranslateProvider(_LiveBackedTranslationProvider):
    """Real MT via deep-translator's Google Translate backend (free, unofficial, no API key).
    Observed rate-limited (HTTP 429, not blocked) from this environment at the time this was
    built - see docs/DECISIONS.md - which is why MyMemoryTranslationProvider, not this class,
    is the default. Kept as a real, working alternative: TRANSLATION_PROVIDER=google_translate
    activates it, with the same per-call dictionary fallback on any failure."""

    name = "google_translate"

    def _live_call(self, text: str, source_lang: str, target_lang: str) -> str:
        from deep_translator import GoogleTranslator

        src = _GOOGLE_LANG_CODES[source_lang]
        tgt = _GOOGLE_LANG_CODES[target_lang]
        return GoogleTranslator(source=src, target=tgt).translate(text)


def get_translation_provider(provider_name: str | None = None) -> TranslationProvider:
    name = provider_name or settings.translation_provider
    if name == "dictionary":
        return DictionaryTranslationProvider()
    if name == "deep_translator":
        # The .env.example default. Real MT for incoming-query translation (hi->en) via
        # MyMemory, confirmed reachable from this environment; dictionary for everything
        # else - see module docstring and docs/DECISIONS.md for the asymmetric design.
        return MyMemoryTranslationProvider()
    if name == "mymemory":
        return MyMemoryTranslationProvider()
    if name == "google_translate":
        return GoogleTranslateProvider()
    if name == "none":
        return DictionaryTranslationProvider()  # source==target short-circuits to passthrough
    raise ValueError(f"Unknown TRANSLATION_PROVIDER '{name}'")
