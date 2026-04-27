import json
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


SYSTEM_PROMPT = (
    "You are a wellness coach. You help the user with emotional well-being. "
    "Acknowledge the user's feeling, reflect it briefly, and offer one small, realistic next step."
)

STOP_MARKERS = ["\nUser:", "\nHuman:", "\nAssistant:", "\nCoach:"]


def normalize_prompt(prompt: str) -> str:
    prompt = prompt.strip()
    if not prompt:
        return ""
    return f"{SYSTEM_PROMPT}\n\nUser: {prompt}\nCoach:"


def _ensure_tokenizer_padding(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_base_pipeline(model_name: str):
    tokenizer = _ensure_tokenizer_padding(AutoTokenizer.from_pretrained(model_name))
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return pipeline("text-generation", model=model, tokenizer=tokenizer)


def _load_adapter_pipeline(adapter_dir: Path):
    adapter_config_path = adapter_dir / "adapter_config.json"
    adapter_config = json.loads(adapter_config_path.read_text())
    base_model_name = adapter_config["base_model_name_or_path"]

    tokenizer = _ensure_tokenizer_padding(AutoTokenizer.from_pretrained(base_model_name))
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
    adapter_model = PeftModel.from_pretrained(base_model, str(adapter_dir))

    # Merge the adapter into the base model at inference so the app cannot
    # accidentally fall back to only the base checkpoint.
    merged_model = adapter_model.merge_and_unload()
    return pipeline("text-generation", model=merged_model, tokenizer=tokenizer)


def load_generator(model_name_or_path: str):
    model_path = Path(model_name_or_path)
    if model_path.exists() and (model_path / "adapter_config.json").exists():
        return _load_adapter_pipeline(model_path)
    return _load_base_pipeline(model_name_or_path)


def generate_text(generator, prompt: str, max_new_tokens: int = 120, do_sample: bool = False):
    result = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        return_full_text=False,
        pad_token_id=generator.tokenizer.pad_token_id,
        eos_token_id=generator.tokenizer.eos_token_id,
    )[0]["generated_text"]

    text = result.strip()
    for marker in STOP_MARKERS:
        if marker in text:
            text = text.split(marker, 1)[0].strip()
    return text
