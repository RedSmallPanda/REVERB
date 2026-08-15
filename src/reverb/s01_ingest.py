from __future__ import annotations

import argparse
import random

from .config import load_config, write_jsonl
from .schemas import SeedTask


def looks_usable(rec: dict) -> bool:
    instruction = rec.get("instruction", "").strip()
    output = rec.get("output", "").strip()
    if not instruction:
        return False


    if len(output.split()) < 15:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    import json
    raw = []
    with open(cfg["seeds"]["path"], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw.append(json.loads(line))

    usable = [r for r in raw if looks_usable(r)]
    rng = random.Random(cfg["seeds"]["random_seed"])
    rng.shuffle(usable)

    limit = cfg["seeds"].get("limit")
    if limit:
        usable = usable[:limit]


    seeds = []
    for i, rec in enumerate(usable):
        seeds.append(SeedTask(
            seed_id=f"seed_{i:04d}",
            instruction=rec["instruction"].strip(),
            input=rec.get("input", "").strip(),
            output=rec.get("output", "").strip(),
            split="train",
        ))

    out = cfg["paths"]["seeds"]
    n_written = write_jsonl(out, seeds)
    by_split = {s: sum(1 for x in seeds if x.split == s) for s in ("train", "dev", "test")}
    print(f"raw={len(raw)} usable={len([r for r in raw if looks_usable(r)])} "
          f"kept={n_written} splits={by_split} -> {out}")


if __name__ == "__main__":
    main()
