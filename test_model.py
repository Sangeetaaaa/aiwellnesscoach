import argparse
import os
from pathlib import Path

from model_utils import generate_text, load_generator, normalize_prompt

DEFAULT_BASE_MODEL = os.getenv("BASE_MODEL_ID", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
DEFAULT_FINETUNED_DIR = Path(os.getenv("FINETUNED_MODEL_DIR", "./models/wellness-coach"))


def build_parser():
    parser = argparse.ArgumentParser(description="Test the wellness coach model.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_FINETUNED_DIR),
        help="Model path or Hugging Face model ID.",
    )
    parser.add_argument(
        "--base",
        action="store_true",
        help="Use the configured base model instead of the fine-tuned checkpoint.",
    )
    parser.add_argument(
        "--prompt",
        help="Prompt to generate from. If omitted, interactive mode starts.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare the base model and the fine-tuned model for the same prompt.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable sampling. Disabled by default for more repeatable outputs.",
    )
    return parser


def print_comparison(base_pipe, fine_tuned_pipe, prompt: str, max_new_tokens: int, do_sample: bool):
    print("\nPrompt:")
    print(prompt)
    print("\nBase Model:")
    print(generate_text(base_pipe, prompt, max_new_tokens=max_new_tokens, do_sample=do_sample))
    print("\nFine-Tuned Model:")
    print(generate_text(fine_tuned_pipe, prompt, max_new_tokens=max_new_tokens, do_sample=do_sample))


def main():
    args = build_parser().parse_args()
    model_name = DEFAULT_BASE_MODEL if args.base else args.model

    if not args.base and not Path(model_name).exists() and model_name == str(DEFAULT_FINETUNED_DIR):
        raise SystemExit(
            f"Fine-tuned model not found at {DEFAULT_FINETUNED_DIR}. "
            "Run `venv/bin/python main.py` first, or pass `--base`."
        )

    if args.compare:
        print(f"Loading base model: {DEFAULT_BASE_MODEL}")
        base_pipe = load_generator(DEFAULT_BASE_MODEL)
        print(f"Loading fine-tuned model: {args.model}")
        fine_tuned_pipe = load_generator(args.model)

        if args.prompt:
            prompt = normalize_prompt(args.prompt)
            print_comparison(
                base_pipe,
                fine_tuned_pipe,
                prompt,
                args.max_new_tokens,
                args.do_sample,
            )
            return

        print("Interactive comparison mode. Press Enter on an empty line to exit.")
        while True:
            user_input = input("\nYou: ").strip()
            if not user_input:
                break
            prompt = normalize_prompt(user_input)
            print_comparison(
                base_pipe,
                fine_tuned_pipe,
                prompt,
                args.max_new_tokens,
                args.do_sample,
            )
        return

    print(f"Loading model: {model_name}")
    pipe = load_generator(model_name)

    if args.prompt:
        prompt = normalize_prompt(args.prompt)
        print(generate_text(pipe, prompt, max_new_tokens=args.max_new_tokens, do_sample=args.do_sample))
        return

    print("Interactive mode. Press Enter on an empty line to exit.")
    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            break
        prompt = normalize_prompt(user_input)
        print("\nModel:")
        print(generate_text(pipe, prompt, max_new_tokens=args.max_new_tokens, do_sample=args.do_sample))


if __name__ == "__main__":
    main()
