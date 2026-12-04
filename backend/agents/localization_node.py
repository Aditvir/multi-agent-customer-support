"""
Response translation back to the customer's language (report block diagram: "Deliver ->
Final Response to User, Translated if needed"). Runs last, after guardrails.
"""
from __future__ import annotations

from backend.agents.state import SupportState
from backend.core.logging import get_logger
from backend.services.translation import get_translation_provider, is_predominantly_devanagari

logger = get_logger(__name__)

# Maps a detected_language code to the script-check used to recognise a response the LLM
# already wrote directly in that language (backend/agents/response_agent.py's respond-in-
# language instruction) - extend alongside _RESPONSE_LANGUAGE_NAMES there if a new language
# is added.
_SCRIPT_CHECKS = {"hi": is_predominantly_devanagari}


def response_localization_node(state: SupportState) -> dict:
    detected_language = state.get("detected_language", "en")

    if detected_language == "en":
        return {"response_localized": state["response_text"]}

    response_text = state["response_text"]
    script_check = _SCRIPT_CHECKS.get(detected_language)
    if script_check and script_check(response_text):
        # The live LLM already answered directly in the customer's language - verified by
        # checking the actual response text, not by trusting the instruction was followed,
        # since MockProvider (and any provider that can't follow natural-language
        # instructions) will fall through to the branch below instead. No translation call
        # needed, so no added latency on top of what the generation call already cost.
        logger.info("response_already_in_target_language", target_language=detected_language)
        return {"response_localized": response_text}

    translator = get_translation_provider()
    result = translator.translate(response_text, source_lang="en", target_lang=detected_language)

    logger.info(
        "response_localized",
        target_language=detected_language,
        fully_covered=result.fully_covered,
    )

    return {"response_localized": result.text}
