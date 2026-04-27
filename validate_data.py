import json
from pathlib import Path


DATA_PATH = Path("data.jsonl")


def main():
    records = []
    with DATA_PATH.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            prompt = record["prompt"].strip()
            completion = record["completion"].strip()
            records.append((line_number, prompt, completion))

    seen_prompts = {}
    duplicate_prompts = []
    empty_fields = []

    for line_number, prompt, completion in records:
        if not prompt or not completion:
            empty_fields.append(line_number)
        if prompt in seen_prompts and seen_prompts[prompt] != completion:
            duplicate_prompts.append((prompt, seen_prompts[prompt], completion, line_number))
        seen_prompts[prompt] = completion

    print(f"examples: {len(records)}")
    if empty_fields:
        print(f"empty fields on lines: {empty_fields}")
    if duplicate_prompts:
        print("conflicting duplicate prompts:")
        for prompt, first_completion, second_completion, line_number in duplicate_prompts:
            print(f"- line {line_number}: {prompt!r}")
            print(f"  first: {first_completion}")
            print(f"  second: {second_completion}")
    if not empty_fields and not duplicate_prompts:
        print("dataset validation passed")


if __name__ == "__main__":
    main()
