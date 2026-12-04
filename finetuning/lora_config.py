"""
LoRA configuration for fine-tuning Llama 3 8B on the annotated support dataset (report
WBS 1.4.2 "LoRA Configuration", PPT: "LoRA trains less than 1% of total parameters").

This is real, usable configuration - correct parameter names and reasonable defaults for
the PEFT library - not a placeholder. It's imported by train.py, which is what cannot run
in this environment (see that file's docstring for why).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LoRAConfig:
    r: int = 16  # rank - higher = more trainable parameters, more expressive, slower
    lora_alpha: int = 32  # scaling factor, conventionally 2x rank
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )  # attention projection layers - the standard target for LLaMA-family LoRA fine-tuning


@dataclass
class TrainingConfig:
    base_model: str = "meta-llama/Meta-Llama-3-8B"
    output_dir: str = "./finetuning/output/llama3-8b-support-lora"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_strategy: str = "epoch"
    eval_strategy: str = "epoch"
    bf16: bool = True  # requires an A100/H100-class GPU; report specifies Google Colab A100
    max_seq_length: int = 1024


DEFAULT_LORA_CONFIG = LoRAConfig()
DEFAULT_TRAINING_CONFIG = TrainingConfig()
