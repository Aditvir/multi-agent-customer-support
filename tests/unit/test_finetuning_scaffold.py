"""
Tests for the parts of the fine-tuning pipeline that don't require a GPU: dataset
formatting and configuration. The actual training loop (finetuning/train.py's main()) is
not tested here because it cannot run in this environment - see that file's docstring.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from finetuning.lora_config import DEFAULT_LORA_CONFIG, DEFAULT_TRAINING_CONFIG  # noqa: E402
from finetuning.train import format_instruction  # noqa: E402


class TestLoRAConfig:
    def test_default_config_targets_attention_projections(self):
        assert "q_proj" in DEFAULT_LORA_CONFIG.target_modules
        assert "v_proj" in DEFAULT_LORA_CONFIG.target_modules

    def test_training_config_specifies_llama3_base_model(self):
        assert "Llama-3" in DEFAULT_TRAINING_CONFIG.base_model


class TestFormatInstruction:
    def test_formats_entry_into_chat_message_structure(self):
        entry = {
            "query": "When will my refund arrive?",
            "intent": "refund",
            "sentiment": "neutral",
            "answer": "Refunds take 5-7 business days.",
        }
        formatted = format_instruction(entry)
        roles = [m["role"] for m in formatted["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert formatted["messages"][1]["content"] == entry["query"]
        assert formatted["messages"][2]["content"] == entry["answer"]

    def test_intent_and_sentiment_labels_are_folded_into_system_prompt(self):
        entry = {
            "query": "q", "intent": "wrong_item", "sentiment": "negative", "answer": "a",
        }
        formatted = format_instruction(entry)
        system_content = formatted["messages"][0]["content"]
        assert "wrong_item" in system_content
        assert "negative" in system_content
