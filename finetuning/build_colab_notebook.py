"""
Builds finetuning/colab_finetune_v2.ipynb.

The notebook embeds finetuning/dataset_validation.py and finetuning/colab_helpers.py verbatim
(as `%%writefile` cells), so the code it runs in Colab is byte-for-byte the code
tests/unit/test_colab_helpers.py tests locally. Re-run this script after changing either file:

    python finetuning/build_colab_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def writefile_cell(name: str) -> dict:
    return code(f"%%writefile {name}\n" + (HERE / name).read_text(encoding="utf-8"))


CELLS = [
    md(r'''
# Fine-tuning Llama 3 8B on dataset v2, then evaluating it (Colab, free T4)

**What changed from the first notebook, and why**
- **Training data**: `data/annotated_dataset_v2/` (about 1,000 rows) instead of 150. Each row's `messages` is the
  *exact* prompt the live system sends (system prompt + retrieved policy text + order details) plus a
  teacher-written reply. The first run trained on the bare question only, so the model never learned to read the
  context it is given in production.
- **Loss on the reply only**: prompts are ~700 tokens and replies ~100. Training on the whole sequence would
  spend most of the signal on text the model always receives. The prompt is masked (label -100).
- **No `trl`**: its chat-template/masking behaviour has changed between versions and cannot be tested without a
  GPU. Tokenising and masking are plain Python (`colab_helpers.py`), tested on a CPU against the real Llama 3
  tokenizer, then used with the standard `transformers.Trainer`.
- **Evaluation included**: after training, the *same held-out test rows* are answered by (A) base Llama 3 Instruct
  with no fine-tuning, (B) your v1 adapter, (C) the new v2 adapter, and scored with the validators that filtered the
  dataset (right language, every number grounded in the prompt, correct order-handling).

**Before you start** upload, when asked: `train.jsonl`, `validation.jsonl`, `test.jsonl` from
`data/annotated_dataset_v2/`, and (optional, for the v1 comparison) `llama3-8b-support-lora.zip`.

**Time (an estimate, not a measurement)**: the first run did 105 examples x 3 epochs in 179 s. v2 examples are
roughly 2-3x longer and there are about 8x as many, so expect on the order of 1 to 1.5 hours of training and
~30-40 minutes for the three-way evaluation. Checkpoints are saved each epoch (optionally to Google Drive) so a
disconnect does not lose the run.

**What has and has not been tested**: the tokenising/masking and scoring code is tested locally. The Colab/GPU
cells (model loading, `Trainer`, generation) have **not** been executed. If one fails, it is most likely a
library-version issue; the error message will say which.
'''),
    md("## Step 1 - GPU and dependencies\nRuntime -> Change runtime type -> **T4 GPU** -> Save, before running anything."),
    code(r'''
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# transformers/peft/accelerate pinned to the versions the first run and the evaluation notebook used
# successfully; bitsandbytes unpinned (Colab's CUDA build has outrun specific pins before).
!pip install -q "transformers==4.46.3" "peft==0.13.2" "accelerate==1.1.1" "datasets==3.1.0" -U bitsandbytes
'''),
    md("## Step 2 - Hugging Face login\nLlama 3 is gated: accept the license at huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct first."),
    code(r'''
from huggingface_hub import login
login()
'''),
    md("## Step 3 - Upload the dataset\nSelect `train.jsonl`, `validation.jsonl` and `test.jsonl` together."),
    code(r'''
from google.colab import files
uploaded = files.upload()
for name in ("train.jsonl", "validation.jsonl", "test.jsonl"):
    assert name in uploaded, f"{name} was not uploaded"
print("Got:", list(uploaded))
'''),
    md("## Step 4 - Helper code (tested locally; embedded verbatim)"),
    writefile_cell("dataset_validation.py"),
    writefile_cell("colab_helpers.py"),
    md("## Step 5 - Tokenise with the loss on the reply only"),
    code(r'''
import json, statistics
from transformers import AutoTokenizer
import colab_helpers as ch

BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
MAX_LEN = 1536   # prompt + reply; longer rows are dropped, never truncated mid-answer

def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]

train_entries, val_entries, test_entries = load("train.jsonl"), load("validation.jsonl"), load("test.jsonl")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

train_rows, dropped_train = ch.build_dataset_rows(tokenizer, train_entries, MAX_LEN)
val_rows, dropped_val = ch.build_dataset_rows(tokenizer, val_entries, MAX_LEN)
lengths = [len(r["input_ids"]) for r in train_rows]
trained = [sum(1 for l in r["labels"] if l != -100) for r in train_rows]
print(f"train {len(train_rows)} (dropped {dropped_train} too long) | validation {len(val_rows)} (dropped {dropped_val}) | test {len(test_entries)}")
print(f"tokens per example: median {statistics.median(lengths):.0f}, max {max(lengths)} | tokens the loss covers: median {statistics.median(trained):.0f}")

# Look at one example to confirm the masking: only the reply should be trained on.
ex = train_rows[0]
print("\n--- PROMPT (ignored by the loss), last 300 characters ---")
print(tokenizer.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l == -100])[-300:])
print("\n--- REPLY (what the loss trains on) ---")
print(tokenizer.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]))
'''),
    md("## Step 6 - Load the base model in 4-bit and add LoRA\nSame LoRA settings as the first run (r=16, alpha=32, dropout 0.05, q/k/v/o)."),
    code(r'''
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb_config, device_map="auto")
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
))
model.print_trainable_parameters()
'''),
    md('''
## Step 7 - Train
`USE_DRIVE = True` saves checkpoints to your Google Drive so a Colab disconnect does not lose them, and the cell
resumes from the newest checkpoint if one exists. Watch `eval_loss` after each epoch: if it starts rising while
training loss keeps falling, that is overfitting and the epoch-2 checkpoint may be better than epoch 3.

If you hit a CUDA out-of-memory error: set `BATCH = 1` and `ACCUM = 16` (the effective batch stays 16).
'''),
    code(r'''
import glob, os
from datasets import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq

USE_DRIVE = True
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUTPUT_DIR = "/content/drive/MyDrive/capstone_lora_v2"
else:
    OUTPUT_DIR = "./llama3-8b-support-lora-v2"
BATCH, ACCUM = 2, 8   # effective batch size 16

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH,
    gradient_accumulation_steps=ACCUM,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
    logging_steps=10, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
    fp16=True, optim="paged_adamw_8bit",
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    report_to="none",
)
trainer = Trainer(
    model=model, args=args,
    train_dataset=Dataset.from_list(train_rows), eval_dataset=Dataset.from_list(val_rows),
    data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100),
)
resume = max(glob.glob(f"{OUTPUT_DIR}/checkpoint-*"), key=os.path.getmtime, default=None)
print("Resuming from", resume) if resume else print("Starting a fresh run")
trainer.train(resume_from_checkpoint=resume)
'''),
    md("## Step 8 - Save the v2 adapter"),
    code(r'''
import shutil
ADAPTER_V2 = "llama3-8b-support-lora-v2"
trainer.save_model(ADAPTER_V2)
tokenizer.save_pretrained(ADAPTER_V2)
shutil.make_archive(ADAPTER_V2, "zip", ADAPTER_V2)
files.download(ADAPTER_V2 + ".zip")    # keep this: it is the model
'''),
    md('''
## Step 9 - Evaluate on the held-out test set (three systems, same prompts)
Optional: upload your v1 adapter (`llama3-8b-support-lora.zip`) to include it in the comparison; press Cancel to skip.
Set `N_EVAL` lower (e.g. 40) for a quicker, rougher run.
'''),
    code(r'''
import zipfile
print("Select llama3-8b-support-lora.zip (v1) or cancel to skip the v1 comparison")
try:
    up = files.upload()
except Exception:
    up = {}
HAVE_V1 = False
if up:
    with zipfile.ZipFile(list(up)[0]) as z:
        z.extractall("v1_adapter")
    model.load_adapter("v1_adapter", adapter_name="v1")
    HAVE_V1 = True
print("v1 adapter loaded" if HAVE_V1 else "v1 comparison skipped")
'''),
    code(r'''
import time
N_EVAL = len(test_entries)          # lower this for a quicker run
MAX_NEW_TOKENS = 250
EOT_ID = tokenizer.convert_tokens_to_ids("<|eot_id|>")
model.eval()
model.config.use_cache = True

def generate_reply(messages):
    # Exactly the prompt production sends: [system, user] + the assistant header.
    input_ids = tokenizer.apply_chat_template(messages[:2], add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
            max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
            eos_token_id=[tokenizer.eos_token_id, EOT_ID], pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0][input_ids.shape[-1]:], skip_special_tokens=True).strip()

def run_system(label, activate):
    start, replies = time.time(), []
    for i, entry in enumerate(test_entries[:N_EVAL], 1):
        replies.append(activate(lambda: generate_reply(entry["messages"])))
        if i % 10 == 0:
            print(f"  {label}: {i}/{N_EVAL}  ({(time.time() - start) / i:.1f}s per reply)")
    return replies

def with_base(fn):
    with model.disable_adapter():
        return fn()
def with_adapter(name):
    def run(fn):
        model.set_adapter(name)
        return fn()
    return run

generations = {}
print("A) base Llama 3 Instruct, no fine-tuning")
generations["A_base_no_finetuning"] = run_system("base", with_base)
if HAVE_V1:
    print("B) v1 adapter (150 template rows, no context in training)")
    generations["B_v1_adapter"] = run_system("v1", with_adapter("v1"))
print("C) v2 adapter (this notebook)")
generations["C_v2_adapter"] = run_system("v2", with_adapter("default"))
'''),
    code(r'''
subset = test_entries[:N_EVAL]
results = {name: ch.evaluate_generations(subset, replies) for name, replies in generations.items()}

print(f"{'system':<24}{'valid':>8}{'F1 vs teacher':>16}{'avg words':>11}   top errors")
for name, r in results.items():
    top = ", ".join(f"{k}={v}" for k, v in sorted(r["error_counts"].items(), key=lambda kv: -kv[1])[:3]) or "-"
    print(f"{name:<24}{r['valid_rate']:>8.1%}{r['mean_token_f1_vs_teacher']:>16.3f}{r['mean_words']:>11.1f}   {top}")

print("\nwarnings (replies a human should look at):")
for name, r in results.items():
    print(f"  {name}: {r['warning_counts'] or '-'}")

print("\n=== five examples side by side ===")
for i in range(0, min(5, N_EVAL)):
    e = subset[i]
    print(f"\n[{e['intent']}/{e['language_style']}/{e['action_mode']}] {e['query'][:140]}")
    print("  TEACHER:", e["answer"][:260])
    for name, replies in generations.items():
        print(f"  {name}:", replies[i][:260])
'''),
    md("## Step 10 - Download the evaluation results (for the report)"),
    code(r'''
out = {
    "n_eval": N_EVAL, "summary": results,
    "per_entry": [
        {"id": e["id"], "intent": e["intent"], "language_style": e["language_style"], "action_mode": e["action_mode"],
         "teacher_answer": e["answer"], **{name: replies[i] for name, replies in generations.items()}}
        for i, e in enumerate(subset)
    ],
}
with open("v2_evaluation_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
files.download("v2_evaluation_results.json")
'''),
    md('''
## How to report this honestly
- "valid" means the reply passed the automatic checks (right language, no number that is not in the prompt, correct
  order-handling). It is a **rule-based proxy for quality, not a human judgement**; say so.
- Token F1 against the teacher's reply measures similarity to *one* acceptable answer, not correctness.
- The teacher was a larger hosted model, so this is **distillation**: the fine-tuned model is judged against the
  model it learned from. A gap to the teacher is expected; the interesting comparison is A -> B -> C.
- If C is not clearly better than A on `valid`, report that. It is a finding, not a failure.
'''),
]

NOTEBOOK = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "cells": CELLS,
}

if __name__ == "__main__":
    out = HERE / "colab_finetune_v2.ipynb"
    out.write_text(json.dumps(NOTEBOOK, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(CELLS)} cells)")
