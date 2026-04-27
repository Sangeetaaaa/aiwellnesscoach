import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from model_utils import SYSTEM_PROMPT

BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
OUTPUT_DIR = os.getenv("FINETUNED_MODEL_DIR", "./models/wellness-coach")
DATA_CACHE_DIR = Path(os.getenv("DATA_CACHE_DIR", "./.cache/hf-datasets"))
TRAIN_EPOCHS = int(os.getenv("TRAIN_EPOCHS", "3"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-4"))
USE_CPU = not torch.cuda.is_available()
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "256"))
TRAIN_BATCH_SIZE = int(os.getenv("TRAIN_BATCH_SIZE", "4"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "1"))

if USE_CPU:
    torch.set_num_threads(max(1, os.cpu_count() or 1))

DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID)

dataset = load_dataset("json", data_files="data.jsonl", cache_dir=str(DATA_CACHE_DIR))


def format_example(example):
    prompt = example["prompt"].strip()
    completion = example["completion"].strip()
    return {"text": f"{SYSTEM_PROMPT}\n\nUser: {prompt}\nCoach: {completion}"}


dataset = dataset.map(format_example)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

trainer = SFTTrainer(
    model=model,
    args=SFTConfig(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        max_length=MAX_LENGTH,
        report_to="none",
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=TRAIN_EPOCHS,
        logging_steps=5,
        save_strategy="no",
        bf16=False,
        fp16=False,
        use_cpu=USE_CPU,
    ),
    train_dataset=dataset["train"],
    processing_class=tokenizer,
    peft_config=lora_config,
)

trainer.train()
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
