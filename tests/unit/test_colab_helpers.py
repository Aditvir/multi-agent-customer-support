"""
Tests for finetuning/colab_helpers.py, the code the v2 Colab notebook runs.

The masking logic is the part most likely to silently ruin a training run (labels shifted by
one, the prompt not masked, the end-of-turn token missing), and the notebook cannot be
exercised without a GPU, so it is tested here on a CPU: with a fake tokenizer anywhere, and
against the REAL Llama 3 tokenizer when `transformers` is installed (skipped otherwise, so CI
and the main venv are unaffected).
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from finetuning import colab_helpers as ch  # noqa: E402

ADAPTER_DIR = PROJECT_ROOT / "finetuning" / "output" / "llama3-8b-support-lora"

MESSAGES = [
    {"role": "system", "content": "You are a support agent. Use ONLY the information below."},
    {"role": "user", "content": "Customer message: where is my refund?\n\nOrder details:\n- Order ID: ORD10007"},
    {"role": "assistant", "content": "I'm sorry for the wait. I checked ORD10007 and a refund is being processed."},
]


class FakeTokenizer:
    """Characters as ids; a '<|eot_id|>' marker is one id. Just enough API to test the logic."""

    def _enc(self, text):
        return [ord(c) for c in text.replace(ch.EOT, "\x01")]

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True):
        text = "".join(f"[{m['role']}]{m['content']}\x02" for m in messages)
        if add_generation_prompt:
            text += "[assistant]"
        return self._enc(text)

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": self._enc(text)}


class TestBuildExample:
    def test_loss_covers_only_the_assistant_reply_and_its_end_token(self):
        tok = FakeTokenizer()
        row = ch.build_example(tok, MESSAGES, max_len=10_000)
        n_prompt = len(tok.apply_chat_template(MESSAGES[:2], add_generation_prompt=True))
        assert len(row["input_ids"]) == len(row["labels"]) == len(row["attention_mask"])
        assert all(label == -100 for label in row["labels"][:n_prompt])           # prompt: ignored
        assert row["labels"][n_prompt:] == row["input_ids"][n_prompt:]            # reply: trained on
        assert row["labels"][-1] == 1                                             # ...ending in the end-of-turn id

    def test_too_long_rows_are_dropped_not_truncated(self):
        assert ch.build_example(FakeTokenizer(), MESSAGES, max_len=20) is None

    def test_build_dataset_rows_counts_what_it_dropped(self):
        long_entry = {"messages": [MESSAGES[0], {**MESSAGES[1], "content": "x" * 500}, MESSAGES[2]]}
        rows, dropped = ch.build_dataset_rows(FakeTokenizer(), [{"messages": MESSAGES}, long_entry], max_len=300)
        assert len(rows) == 1 and dropped == 1


class TestRealLlama3Tokenizer:
    @pytest.fixture(scope="class")
    def tok(self):
        pytest.importorskip("transformers")
        if not (ADAPTER_DIR / "tokenizer.json").exists():
            pytest.skip("saved adapter tokenizer not present")
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(ADAPTER_DIR))

    def test_split_reproduces_the_official_chat_template_exactly(self, tok):
        """If my prompt + answer concatenation differed from how the template renders the full
        conversation, the model would train on text it never sees at inference."""
        full = tok.apply_chat_template(MESSAGES, tokenize=True)
        assert ch.build_example(tok, MESSAGES, max_len=4096)["input_ids"] == full

    def test_trained_span_decodes_to_exactly_the_answer_plus_end_token(self, tok):
        row = ch.build_example(tok, MESSAGES, max_len=4096)
        trained = [t for t, label in zip(row["input_ids"], row["labels"]) if label != -100]
        assert tok.decode(trained) == MESSAGES[2]["content"] + ch.EOT
        assert trained[-1] == tok.convert_tokens_to_ids(ch.EOT)

    def test_prompt_ends_at_the_assistant_header_so_inference_matches(self, tok):
        row = ch.build_example(tok, MESSAGES, max_len=4096)
        prompt = [t for t, label in zip(row["input_ids"], row["labels"]) if label == -100]
        assert prompt == tok.apply_chat_template(MESSAGES[:2], add_generation_prompt=True, tokenize=True)
        # the model is asked to continue from exactly the assistant header, as at inference
        assert tok.decode(prompt).endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")

    def test_hindi_answer_round_trips(self, tok):
        hindi = [*MESSAGES[:2], {"role": "assistant", "content": "आपके ऑर्डर ORD10007 के लिए खेद है।"}]
        row = ch.build_example(tok, hindi, max_len=4096)
        assert row["input_ids"] == tok.apply_chat_template(hindi, tokenize=True)

    def test_every_pilot_dataset_row_matches_the_template(self, tok):
        import json

        path = PROJECT_ROOT / "data" / "annotated_dataset_v2" / "train.jsonl"
        if not path.exists():
            pytest.skip("dataset v2 not built yet")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for entry in rows:
            built = ch.build_example(tok, entry["messages"], max_len=10_000)
            assert built["input_ids"] == tok.apply_chat_template(entry["messages"], tokenize=True), entry["id"]


class TestEvaluation:
    ENTRY = {
        "detected_language": "en", "action_mode": "order_found", "intent": "delay",
        "pipeline_sentiment": "negative", "language_style": "en",
        "order_facts": {"order_id": "ORD10007", "product_name": "Earbuds", "status": "delayed"},
        "answer": "I'm sorry for the delay with ORD10007; please wait 48 hours.",
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "Customer message: late\n\n- before contacting support: wait 48 hours\n- Order ID: ORD10007\n- Status: delayed"},
            {"role": "assistant", "content": "x"},
        ],
    }

    def test_good_reply_scores_valid_and_a_hallucinated_number_does_not(self):
        good = "I'm sorry for the delay. ORD10007 is delayed; please wait 48 hours."
        bad = "I'm sorry for the delay. ORD10007 will arrive within 3 days and you get 500 rupees."
        result = ch.evaluate_generations([self.ENTRY, self.ENTRY], [good, bad])
        assert result["n"] == 2 and result["valid_rate"] == 0.5
        assert result["error_counts"] == {"ungrounded_number": 1}

    def test_token_f1(self):
        assert ch.token_f1("the order is delayed", "the order is delayed") == 1.0
        assert ch.token_f1("completely different words", "the order is delayed") == 0.0
        assert 0 < ch.token_f1("the order is late", "the order is delayed") < 1
        assert ch.token_f1("", "anything") == 0.0

    def test_empty_generation_is_an_error_not_a_crash(self):
        result = ch.evaluate_generations([self.ENTRY], [""])
        assert result["valid_rate"] == 0.0 and "too_short" in result["error_counts"]
