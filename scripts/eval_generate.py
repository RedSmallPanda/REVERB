from __future__ import annotations

import argparse
import json
import pathlib
import re

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--inputs", default="eval/inputs.jsonl")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inputs, encoding="utf-8")]
    out_path = pathlib.Path(f"eval/responses_{args.tag}.jsonl")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["uid"] for l in open(out_path, encoding="utf-8")}
        rows = [r for r in rows if r["uid"] not in done]
    print(f"to generate: {len(rows)} (resumed past {len(done)})")

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype="bfloat16", device_map="cuda")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"loaded adapter: {args.adapter}")
    model.eval()

    def render(prompt: str) -> str:
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True)

    with open(out_path, "a", encoding="utf-8") as fout:
        for i in tqdm(range(0, len(rows), args.batch), desc=f"generate[{args.tag}]"):
            batch = rows[i:i + args.batch]
            texts = [render(r["prompt"]) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True,
                      truncation=True, max_length=4096).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=args.max_new_tokens,
                    do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for r, seq in zip(batch, out):
                gen = seq[enc["input_ids"].shape[1]:]
                text = tok.decode(gen, skip_special_tokens=True)
                text = THINK_RE.sub("", text).strip()
                fout.write(json.dumps({"uid": r["uid"], "response": text},
                                      ensure_ascii=False) + "\n")
            fout.flush()
    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
