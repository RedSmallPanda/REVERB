from __future__ import annotations

import argparse

from tqdm import tqdm

from .client import ChatClient
from .config import load_config, parse_llm_json, read_jsonl, write_jsonl
from .prompts import FLIP_CONSTRAINT
from .schemas import ConstrainedPrompt, FlipRecord


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    prompts = read_jsonl(cfg["paths"]["constrained_prompts"], ConstrainedPrompt)
    client = ChatClient(cfg["api"]["cache_dir"], region=cfg["api"].get("region"))
    model = cfg["models"]["teacher"]

    flips: list[FlipRecord] = []
    failures = 0
    for prompt in tqdm(prompts, desc="flip constraints"):
        for atom in prompt.constraints:
            resp = client.chat(
                model=model,
                messages=[{"role": "user", "content": FLIP_CONSTRAINT.format(
                    instruction=prompt.text, constraint=atom.text)}],
                temperature=cfg["flip"].get("temperature", 0.3),
                max_tokens=2048,
            )
            try:
                obj = parse_llm_json(resp["text"])
                flipped_text = obj["flipped_constraint"].strip()
                cf_prompt = obj["modified_instruction"].strip()
                valid = bool(obj.get("is_valid_opposite", True))
                note = str(obj.get("note", ""))
            except Exception as e:
                failures += 1
                continue


            if cf_prompt == prompt.text or flipped_text == atom.text:
                valid = False
                note = (note + " | flip did not change the prompt").strip(" |")

            flips.append(FlipRecord(
                flip_id=f"{prompt.prompt_id}_f{atom.position:02d}",
                prompt_id=prompt.prompt_id,
                seed_id=prompt.seed_id,
                flipped_constraint_id=atom.constraint_id,
                original_constraint=atom.text,
                flipped_constraint=flipped_text,
                original_prompt=prompt.text,
                counterfactual_prompt=cf_prompt,
                flip_valid=valid,
                flip_check_note=note,
                split=prompt.split,
            ))

    out = cfg["paths"]["flips"]
    n = write_jsonl(out, flips)
    n_valid = sum(1 for f in flips if f.flip_valid)
    print(f"flips={n} valid={n_valid} parse_failures={failures} -> {out}")


if __name__ == "__main__":
    main()
