"""
LoRA fine-tuning of Llama 3 8B on the annotated support dataset (report WBS 1.4.4 "Model
Training").

WHY THIS SCRIPT HAS NEVER BEEN RUN, STATED PLAINLY:
  1. No GPU is available in this development sandbox (`nvidia-smi` confirmed not found) -
     LoRA fine-tuning an 8B model on CPU is not practical at any scale relevant here.
  2. This sandbox has no network route to huggingface.co (confirmed via direct connection
     test, not assumed - see docs/LIMITATIONS.md), so even the base model weights
     (meta-llama/Meta-Llama-3-8B) cannot be downloaded here.
  3. The report's own numbers put a full run at ~334 GPU-hours on a Colab A100 - not a
     6-day-prototype-compatible activity in any environment, GPU access or not.

WHAT IS REAL: the code below is syntactically valid, logically complete, and uses the
correct HuggingFace Transformers + PEFT APIs for this task (verified via `python -m py_compile`
and a structural review, since execution isn't possible here - see docs/LIMITATIONS.md for
exactly what "verified" means for this file). Running it on a machine with GPU access and
network access to HuggingFace requires only: `pip install torch transformers peft datasets
accelerate bitsandbytes` and `huggingface-cli login` (Llama 3 requires accepting Meta's
license on HuggingFace first).

Usage (on a real GPU machine, not here):
    python finetuning/train.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from finetuning.lora_config import DEFAULT_LORA_CONFIG, DEFAULT_TRAINING_CONFIG  # noqa: E402


def format_instruction(entry: dict) -> dict:
    """Converts one annotated dataset entry into the instruction-tuning format LLaMA-family
    chat fine-tuning expects. Intent and sentiment labels are folded into the prompt as
    context the model should condition its tone and content on - not thrown away after
    dataset curation, which would waste the annotation effort WBS 1.2 put into labeling them."""
    system = (
        "You are a customer support agent for an Indian e-commerce platform. "
        f"The customer's message has been classified as intent={entry['intent']}, "
        f"sentiment={entry['sentiment']}. Respond accurately and empathetically using only "
        "the policy information you have been trained on."
    )
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": entry["query"]},
            {"role": "assistant", "content": entry["answer"]},
        ]
    }


def load_formatted_dataset(split: str) -> list[dict]:
    path = PROJECT_ROOT / "data" / "annotated_dataset" / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python finetuning/generate_dataset.py` first."
        )
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [format_instruction(e) for e in entries]


def main() -> None:
    # Imports are deliberately deferred into main() rather than module-level: this lets
    # `from finetuning.train import format_instruction` (used in finetuning/tests, and by
    # anyone inspecting the formatting logic) work without requiring torch/transformers/peft
    # to be installed at all - those are only needed to actually train.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
    )
    from trl import SFTTrainer  # HuggingFace TRL: supervised fine-tuning trainer

    lora_cfg = DEFAULT_LORA_CONFIG
    train_cfg = DEFAULT_TRAINING_CONFIG

    print(f"Loading base model: {train_cfg.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(train_cfg.base_model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        train_cfg.base_model,
        torch_dtype=torch.bfloat16 if train_cfg.bf16 else torch.float32,
        device_map="auto",
    )

    peft_config = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        bias=lora_cfg.bias,
        task_type=lora_cfg.task_type,
        target_modules=lora_cfg.target_modules,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()  # should report <1% trainable, matching the PPT's claim

    train_data = Dataset.from_list(load_formatted_dataset("train"))
    eval_data = Dataset.from_list(load_formatted_dataset("validation"))

    training_args = TrainingArguments(
        output_dir=train_cfg.output_dir,
        num_train_epochs=train_cfg.num_train_epochs,
        per_device_train_batch_size=train_cfg.per_device_train_batch_size,
        gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
        learning_rate=train_cfg.learning_rate,
        warmup_ratio=train_cfg.warmup_ratio,
        logging_steps=train_cfg.logging_steps,
        save_strategy=train_cfg.save_strategy,
        eval_strategy=train_cfg.eval_strategy,
        bf16=train_cfg.bf16,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        tokenizer=tokenizer,
        max_seq_length=train_cfg.max_seq_length,
    )

    trainer.train()
    trainer.save_model(train_cfg.output_dir)
    print(f"Fine-tuned adapter saved to {train_cfg.output_dir}")
    print(
        "To use this model, implement backend/core/llm_provider.py's LlamaProvider to load "
        f"the base model + this adapter from {train_cfg.output_dir}, and set LLM_PROVIDER=llama."
    )


if __name__ == "__main__":
    main()
