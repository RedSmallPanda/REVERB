from __future__ import annotations

import argparse
import json

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"


def load_dpo_dataset(path: str) -> Dataset:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    data = {
        "prompt":   [[{"role": "user", "content": r["prompt"]}] for r in rows],
        "chosen":   [[{"role": "assistant", "content": r["chosen"]}] for r in rows],
        "rejected": [[{"role": "assistant", "content": r["rejected"]}] for r in rows],
    }
    return Dataset.from_dict(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/dpo.jsonl")
    ap.add_argument("--output", default="checkpoints/qwen3.5-9b-reverb-dpo")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    dataset = load_dpo_dataset(args.data)
    print(f"training examples: {len(dataset)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype="bfloat16", attn_implementation="sdpa",
    )

    peft_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    train_args = DPOConfig(
        output_dir=args.output,
        beta=0.1,
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        max_length=4096,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    from transformers.trainer_utils import get_last_checkpoint
    last_ckpt = get_last_checkpoint(args.output)
    if last_ckpt:
        print(f"resuming from {last_ckpt}")
    trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.save_model(args.output)
    print(f"saved adapter to {args.output}")


if __name__ == "__main__":
    main()
