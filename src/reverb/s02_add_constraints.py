from __future__ import annotations

import argparse
import random

from tqdm import tqdm

from .client import ChatClient
from .config import load_config, parse_llm_json, read_jsonl, write_jsonl
from .prompts import render_add_constraint
from .schemas import AtomicConstraint, ConstrainedPrompt, SeedTask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    seeds = read_jsonl(cfg["paths"]["seeds"], SeedTask)
    client = ChatClient(cfg["api"]["cache_dir"], region=cfg["api"].get("region"))
    model = cfg["models"]["teacher"]
    ccfg = cfg["constraints"]
    rng = random.Random(cfg["seeds"]["random_seed"])

    chains = ccfg.get("chains_per_seed", 1)
    prompts: list[ConstrainedPrompt] = []
    failures = 0
    for seed in tqdm(seeds, desc="add constraints"):
        base = seed.instruction if not seed.input else f"{seed.instruction}\n{seed.input}"
        for g in range(chains):

            n_cons = rng.randint(ccfg["min_per_seed"], ccfg["max_per_seed"])
            categories = rng.sample(ccfg["categories"],
                                    k=min(n_cons, len(ccfg["categories"])))
            current = base
            atoms: list[AtomicConstraint] = []
            ok = True
            for pos, cat in enumerate(categories):
                resp = client.chat(
                    model=model,
                    messages=[{"role": "user",
                               "content": render_add_constraint(current, cat)}],
                    temperature=ccfg.get("temperature", 0.7),
                    max_tokens=2048,


                    sample_index=g,
                )
                try:
                    obj = parse_llm_json(resp["text"])
                    current = obj["modified_instruction"].strip()
                    atoms.append(AtomicConstraint(
                        constraint_id=f"{seed.seed_id}_g{g}_c{pos:02d}",
                        seed_id=seed.seed_id,
                        category=cat,
                        text=obj["added_constraint"].strip(),
                        position=pos,
                    ))
                except Exception:
                    ok = False
                    break
            if not ok or not atoms:
                failures += 1
                continue
            prompts.append(ConstrainedPrompt(
                prompt_id=f"{seed.seed_id}_g{g}_L{len(atoms)}",
                seed_id=seed.seed_id,
                text=current,
                constraints=atoms,
                split=seed.split,
            ))

    out = cfg["paths"]["constrained_prompts"]
    n = write_jsonl(out, prompts)
    total_atoms = sum(len(p.constraints) for p in prompts)
    print(f"prompts={n} atomic_constraints={total_atoms} failures={failures} -> {out}")


if __name__ == "__main__":
    main()
