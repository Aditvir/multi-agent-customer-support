"""
Tests for the v2 dataset pipeline (finetuning/generate_dataset_v2.py and
finetuning/dataset_validation.py). No network and no API key: the teacher is the offline
FakeTeacher, and everything else is pure functions over dicts.

The validators are the point of these tests. A pipeline that rejects nothing is
indistinguishable from one that checks nothing, so every error/warning code has a case that
must trigger it and a near-miss case that must not.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from finetuning import dataset_validation as dv  # noqa: E402
from finetuning import generate_dataset_v2 as gen  # noqa: E402


def make_entry(**overrides) -> dict:
    """A valid English order_found entry; override fields to break exactly one rule."""
    entry = {
        "id": 1,
        "query": "Where is my order ORD10007? It is late.",
        "language_style": "en",
        "detected_language": "en",
        "working_message": "Where is my order ORD10007? It is late.",
        "intent": "delay",
        "classifier_intent": "delay",
        "sentiment": "negative",
        "pipeline_sentiment": "negative",
        "action_mode": "order_found",
        "order_id": "ORD10007",
        "order_facts": {"order_id": "ORD10007", "product_name": "Wireless Bluetooth Earbuds", "status": "delayed"},
        "answer": (
            "I'm sorry your order is late. I checked ORD10007 (Wireless Bluetooth Earbuds) and it is "
            "marked as delayed; the expected date was 2026-08-10. Please wait 48 hours, then contact us."
        ),
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {
                "role": "user",
                "content": (
                    "Customer message: Where is my order ORD10007? It is late.\n\n"
                    "Relevant policy information:\n- Before contacting support: customers are advised to "
                    "wait 48 hours.\n\nOrder details:\n- Order ID: ORD10007\n- Product: Wireless Bluetooth "
                    "Earbuds\n- Status: delayed\n- Order date: 2026-08-03\n- Expected delivery: 2026-08-10\n"
                    "- Refund eligible: True\n- Refund status: none"
                ),
            },
            {"role": "assistant", "content": "x"},
        ],
    }
    entry.update(overrides)
    return entry


class TestValidateEntry:
    def test_a_good_entry_passes_with_no_warnings(self):
        verdict = dv.validate_entry(make_entry())
        assert verdict.ok and verdict.warnings == []

    def test_invented_number_is_an_error(self):
        v = dv.validate_entry(make_entry(answer="I'm sorry. Your ORD10007 refund of 4999 rupees is on its way."))
        assert any(e.startswith("ungrounded_number") for e in v.errors)

    def test_numbers_present_in_the_prompt_are_allowed_even_if_reformatted(self):
        v = dv.validate_entry(make_entry(
            answer="I'm sorry for the delay with ORD10007; it was expected on 10 August 2026."))
        assert v.ok

    def test_devanagari_digits_are_normalised_before_grounding(self):
        entry = make_entry(
            detected_language="hi",
            answer="आपके ऑर्डर ORD10007 के लिए खेद है, कृपया ४८ घंटे प्रतीक्षा करें।",
        )
        assert not any(e.startswith("ungrounded_number") for e in dv.validate_entry(entry).errors)

    def test_english_expected_but_hindi_given(self):
        v = dv.validate_entry(make_entry(answer="आपके ऑर्डर के बारे में खेद है, हम जल्द ही जानकारी देंगे।"))
        assert "expected_english_got_devanagari" in v.errors

    def test_hindi_expected_but_english_given(self):
        v = dv.validate_entry(make_entry(detected_language="hi"))
        assert "expected_hindi_got_other" in v.errors

    def test_markdown_is_rejected(self):
        v = dv.validate_entry(make_entry(answer="**Sorry** for the delay with ORD10007, please wait 48 hours."))
        assert "markdown_in_plain_text_reply" in v.errors

    def test_system_prompt_leak_is_rejected(self):
        v = dv.validate_entry(make_entry(answer="I'm sorry, but my system prompt says to check ORD10007 first."))
        assert "leaks_system_prompt" in v.errors

    def test_too_short_and_too_long(self):
        assert "too_short" in dv.validate_entry(make_entry(answer="Sorry.")).errors
        assert "too_long" in dv.validate_entry(make_entry(answer="Sorry. " * 300)).errors

    def test_order_not_found_must_be_acknowledged(self):
        base = {"action_mode": "order_not_found", "order_facts": None}
        bad = dv.validate_entry(make_entry(**base, answer="I'm sorry about that, I will look into it for you now."))
        good = dv.validate_entry(make_entry(**base, answer="I'm sorry, I couldn't find that order ID in our records. Could you double-check it?"))
        assert "order_not_found_not_acknowledged" in bad.errors
        assert "order_not_found_not_acknowledged" not in good.errors

    def test_outage_must_not_claim_the_order_is_missing(self):
        base = {"action_mode": "lookup_unavailable", "order_facts": None}
        bad = dv.validate_entry(make_entry(**base, answer="I'm sorry, but no such order exists in our records."))
        good = dv.validate_entry(make_entry(**base, answer="I'm sorry, I can't check your order right now because of a system issue. Please try again shortly."))
        assert "claims_order_missing_during_outage" in bad.errors
        assert good.ok

    def test_missing_order_id_prompt_is_only_a_warning(self):
        entry = make_entry(action_mode="no_order_id", order_facts=None,
                           answer="I'm sorry for the delay. These usually arrive within 48 hours.")
        v = dv.validate_entry(entry)
        assert v.ok and "did_not_ask_for_order_id" in v.warnings

    def test_negative_sentiment_without_empathy_is_a_warning(self):
        v = dv.validate_entry(make_entry(answer="ORD10007 is marked as delayed. Please wait 48 hours."))
        assert v.ok and "missing_empathy_for_negative_sentiment" in v.warnings

    def test_ignoring_the_order_details_is_a_warning(self):
        v = dv.validate_entry(make_entry(answer="I'm sorry about this. Packages usually arrive within 48 hours."))
        assert "ignores_order_details" in v.warnings


class TestOrderStatusContradiction:
    @pytest.mark.parametrize("answer,status", [
        ("Your order ORD10093 is still in transit and should arrive soon.", "placed"),   # seen in testing
        ("I'm sorry, but your Yoga Mat order has already been delivered.", "shipped"),
        ("The order is marked as cancelled in our system.", "delayed"),
        ("The status shows as shipped for ORD10007.", "placed"),
        # a real error found in the dataset: the order was delivered, never cancelled
        ("Your prepaid order ORD10071 was cancelled and the refund has been processed.", "delivered"),
    ])
    def test_a_wrong_status_claim_is_detected(self, answer, status):
        assert dv.contradicts_order_status(answer, status)

    @pytest.mark.parametrize("answer,status", [
        ("Your order is marked as delayed and is eligible for a refund.", "delayed"),
        ("Your order is currently in transit.", "shipped"),
        ("The package has been shipped but is running late.", "delayed"),
        ("Once the order is delivered you can start a return.", "shipped"),
        ("If it has been shipped, it can no longer be cancelled.", "placed"),
        ("You can cancel any order before it ships, free of charge.", "placed"),
        # false alarms found on real dataset rows
        ("Because the order was placed on 2026-08-03, the return window has passed.", "delivered"),
        ("It already shows as delivered, so it has been shipped and completed.", "delivered"),
        ("I see your order was delayed; it has since arrived.", "delivered"),
    ])
    def test_correct_or_conditional_statements_are_not_flagged(self, answer, status):
        assert not dv.contradicts_order_status(answer, status)

    def test_it_surfaces_as_a_review_warning_not_a_rejection(self):
        v = dv.validate_entry(make_entry(answer="I'm sorry. Your order ORD10007 has been delivered already."))
        assert v.ok and "states_a_different_order_status" in v.warnings


class TestNearDuplicatesAndSplits:
    @staticmethod
    def _entries(texts: list[str], intent: str = "refund", style: str = "en") -> list[dict]:
        return [{"id": i, "query": t, "intent": intent, "language_style": style} for i, t in enumerate(texts, 1)]

    def test_exact_and_near_duplicates_are_dropped_distinct_ones_kept(self):
        entries = self._entries([
            "Where is my refund for the shoes I returned last week?",
            "Where is my refund for the shoes I returned last week?",
            "where is my refund for the shoes i returned last week",
            "Can I cancel my order before it ships out tomorrow?",
        ])
        kept, dropped = dv.drop_near_duplicates(entries, threshold=0.85)
        assert [e["id"] for e in kept] == [1, 4]
        assert sorted(dropped) == [2, 3]

    def test_split_is_deterministic_stratified_and_partitions_everything(self):
        entries = []
        for intent in ("refund", "delay"):
            for style in ("en", "hi"):
                entries += [{"id": len(entries) + i, "query": f"{intent}{style}{i}", "intent": intent,
                             "language_style": style} for i in range(20)]
        a, b = dv.stratified_split(entries, seed=1), dv.stratified_split(entries, seed=1)
        assert {k: [e["id"] for e in v] for k, v in a.items()} == {k: [e["id"] for e in v] for k, v in b.items()}
        assert sum(len(v) for v in a.values()) == len(entries)
        for split in ("train", "validation", "test"):
            assert {e["intent"] for e in a[split]} == {"refund", "delay"}
            assert {e["language_style"] for e in a[split]} == {"en", "hi"}
        assert len(a["train"]) > len(a["validation"]) and len(a["train"]) > len(a["test"])

    def test_held_out_rows_too_similar_to_training_are_dropped(self):
        train = self._entries(["Where is my refund for the shoes I returned last week?"])
        held = self._entries(["Where is my refund for the shoes I returned last week?",
                              "Does the support team speak Tamil or Telugu?"])
        splits = {"train": train, "validation": [], "test": held}
        cleaned, report = dv.enforce_held_out(splits, threshold=0.6)
        assert [e["query"] for e in cleaned["test"]] == ["Does the support team speak Tamil or Telugu?"]
        assert report["test"]["dropped_too_similar_to_train"] == 1

    def test_review_sample_prioritises_warned_and_hindi_and_covers_intents(self):
        entries = []
        for i in range(120):
            entries.append({"id": i, "intent": ["refund", "delay", "policy", "general"][i % 4],
                            "detected_language": "hi" if i % 10 == 0 else "en",
                            "warnings": ["x"] if i % 15 == 0 else []})
        sample = dv.pick_review_sample(entries, n=40, seed=3)
        assert len(sample) == 40 and len({e["id"] for e in sample}) == 40
        assert sum(bool(e["warnings"]) for e in sample) >= 8          # all 8 warned rows fit in n//4
        assert {e["intent"] for e in sample} == {"refund", "delay", "policy", "general"}


class TestGeneratorHelpers:
    def test_plan_is_deterministic_and_respects_the_scenario_rules(self):
        a, b = gen.plan_tasks(total=200, seed=5), gen.plan_tasks(total=200, seed=5)
        assert a == b
        items = [i for t in a for i in t["items"]]
        assert 190 <= len(items) <= 215
        assert len({i["item_id"] for i in items}) == len(items)
        for item in items:
            assert (item["order_id"] is not None) == (item["action_mode"] in gen.ORDER_MODES_WITH_ID)
            if item["intent"] == "general":
                assert item["action_mode"] == "no_order_needed"
            if item["action_mode"] == "order_not_found":
                assert int(item["order_id"][3:]) > gen.POOL_SIZE + 10000   # outside every order the pool knows

    def test_orders_are_status_compatible_with_the_intent(self):
        pool = gen.load_order_pool()
        assert len(pool) == gen.POOL_SIZE
        for t in gen.plan_tasks(total=300, seed=2):
            for item in t["items"]:
                allowed = gen.COMPATIBLE_STATUSES.get(item["intent"])
                if item["action_mode"] in ("order_found", "lookup_unavailable") and allowed:
                    assert pool[item["order_id"]]["status"].value in allowed, item

    def test_first_30_pool_orders_are_exactly_the_seeded_database_orders(self):
        from scripts.seed_db import _build_orders

        pool = gen.load_order_pool()
        for seeded in _build_orders(30):
            assert pool[seeded["order_id"]] == seeded

    def test_order_id_is_appended_when_the_teacher_forgot_it(self):
        item = {"language_style": "en", "action_mode": "order_found", "order_id": "ORD10007"}
        row, reason = gen._finalise_query(item, "my parcel is late", "my parcel is late")
        assert reason is None and "ORD10007" in row["message"]

    def test_a_message_naming_a_different_order_than_planned_is_rejected(self):
        # Seen in the real pilot: the teacher wrote ORD10121 when told ORD10021. The pipeline
        # extracts the first ID it sees, so the row would be routed to the wrong order.
        item = {"language_style": "en", "action_mode": "order_found", "order_id": "ORD10021"}
        assert gen._finalise_query(item, "my ORD10121 is late", "my ORD10121 is late")[1] == "wrong_order_id"
        row, reason = gen._finalise_query(item, "my ORD10021 is late", "my ord10021 is late")
        assert reason is None and row["message"] == "my ORD10021 is late"

    def test_typographic_variants_are_normalised(self):
        assert gen._clean_text("Non‑Stick Tawa and A‑to‑Z Guarantee") == "Non-Stick Tawa and A-to-Z Guarantee"

    @pytest.mark.parametrize("mode,action_error,facts,order_id,ok", [
        ("order_found", None, {"order_id": "ORD10007"}, "ORD10007", True),
        ("order_found", "order_not_found", None, "ORD10007", False),       # planned found, pipeline didn't
        ("order_found", None, {"order_id": "ORD10099"}, "ORD10007", False),  # found the wrong order
        ("order_not_found", "order_not_found", None, "ORD10500", True),
        ("lookup_unavailable", "lookup_temporarily_unavailable", None, "ORD10007", True),
        ("no_order_id", "no_order_id_provided", None, None, True),
        ("no_order_id", None, None, None, False),
        ("no_order_needed", None, None, None, True),
    ])
    def test_scenario_must_match_what_the_pipeline_actually_did(self, mode, action_error, facts, order_id, ok):
        item = {"action_mode": mode, "order_id": order_id}
        cap = {"action_error": action_error, "order_facts": facts}
        assert gen._mode_matches_pipeline(item, cap) is ok

    def test_unexpected_order_id_is_rejected(self):
        item = {"language_style": "en", "action_mode": "no_order_id", "order_id": None}
        assert gen._finalise_query(item, "order ORD10005 is late", "order ORD10005 is late")[1] == "unexpected_order_id"

    def test_hindi_message_must_actually_be_devanagari(self):
        item = {"language_style": "hi", "action_mode": "no_order_needed", "order_id": None}
        assert gen._finalise_query(item, "where is my refund", "where is my refund")[1] == "hindi_message_not_devanagari"

    def test_json_array_parsing_tolerates_code_fences_and_chatter(self):
        assert gen._parse_json_array('```json\n[{"message": "a", "english": "a"}]\n```')[0]["message"] == "a"
        assert gen._parse_json_array('Sure! Here you go: [{"message": "b"}] hope that helps')[0]["message"] == "b"
        with pytest.raises(ValueError):
            gen._parse_json_array("no array here")

    def test_missing_key_fails_loudly_instead_of_silently_using_the_mock(self, monkeypatch):
        # get_llm_provider() quietly falls back to MockProvider when a key is missing; for
        # dataset generation that would produce a whole dataset of template text.
        from backend.core.config import settings

        monkeypatch.setattr(settings, "groq_api_key", None)  # independent of the dev's config/.env
        with pytest.raises(SystemExit):
            gen.get_teacher("groq")


def test_end_to_end_with_the_offline_teacher(tmp_path, monkeypatch):
    """Runs plan -> queries -> answers -> build against FakeTeacher and checks the files
    and invariants a real run must also satisfy."""
    monkeypatch.setattr(gen, "OUT_DIR", tmp_path)
    monkeypatch.setattr(gen, "WORK_DIR", tmp_path / "work")

    class Args:
        provider, total, limit, rpm, tpm, workers, seed = "fake", 60, None, 100000, 0, 2, 42
        shard = None
        reasoning_effort = "low"
        model = None
        dup_threshold, heldout_threshold, review_size = 0.85, 0.6, 20

    gen.stage_queries(Args)
    gen.stage_answers(Args)
    gen.stage_build(Args)

    splits = {s: [json.loads(x) for x in (tmp_path / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
              for s in ("train", "validation", "test")}
    everything = [e for rows in splits.values() for e in rows]
    assert len(everything) >= 40
    assert len({e["id"] for e in everything}) == len(everything)
    for e in everything:
        assert [m["role"] for m in e["messages"]] == ["system", "user", "assistant"]
        assert e["messages"][2]["content"] == e["answer"]
        assert e["query"].split()[0] in e["messages"][1]["content"] or e["language_style"] != "en"
        assert e["source"] == "synthetic-llm-distillation" and e["human_verified"] is False
    hindi = next(e for e in everything if e["detected_language"] == "hi")
    assert "Respond entirely in natural, fluent Hindi" in hindi["messages"][0]["content"]
    assert (tmp_path / "review_sample.csv").exists() and (tmp_path / "stats.json").exists()

    # resumability: a second run finds nothing left to do and changes nothing
    before = (tmp_path / "work" / "answers.jsonl").read_text(encoding="utf-8")
    gen.stage_queries(Args)
    gen.stage_answers(Args)
    assert (tmp_path / "work" / "answers.jsonl").read_text(encoding="utf-8") == before
