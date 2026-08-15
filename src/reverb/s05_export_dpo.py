from __future__ import annotations

import argparse
from collections import defaultdict

from .config import load_config, read_jsonl, write_jsonl
from .schemas import DPOExample, FlipRecord, GenResponse, PairJudgment


def length_ratio(a: str, b: str) -> float:
    la, lb = max(len(a.split()), 1), max(len(b.split()), 1)
    return min(la, lb) / max(la, lb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ecfg = cfg.get("export", {})
    mode = ecfg.get("mode", "n_plus_1")
    strategy = ecfg.get("original_pair_strategy", "best_recovery")

    flips = {f.flip_id: f for f in read_jsonl(cfg["paths"]["flips"], FlipRecord)}
    resp = {r.response_id: r for r in read_jsonl(cfg["paths"]["responses"], GenResponse)}
    accepted = [j for j in read_jsonl(cfg["paths"]["judgments"], PairJudgment)
                if j.accepted]

    examples: list[DPOExample] = []

    def backward_example(j: PairJudgment) -> DPOExample:
        flip = flips[j.flip_id]
        return DPOExample(
            id=f"{j.candidate_id}_bw", prompt=flip.counterfactual_prompt,
            chosen=resp[j.cf_response_id].text, rejected=resp[j.orig_response_id].text,
            flip_id=j.flip_id, direction="backward", confidence=j.confidence,
            split=flip.split)

    def forward_example(j: PairJudgment) -> DPOExample:
        flip = flips[j.flip_id]
        return DPOExample(
            id=f"{j.candidate_id}_fw", prompt=flip.original_prompt,
            chosen=resp[j.orig_response_id].text, rejected=resp[j.cf_response_id].text,
            flip_id=j.flip_id, direction="forward", confidence=j.confidence,
            split=flip.split)

    if mode == "n_plus_1":

        by_prompt: dict[str, list[PairJudgment]] = defaultdict(list)
        for j in accepted:
            by_prompt[flips[j.flip_id].prompt_id].append(j)

        for prompt_id, group in by_prompt.items():

            for j in group:
                examples.append(backward_example(j))


            if strategy != "best_recovery":
                raise ValueError(f"unknown original_pair_strategy: {strategy}")
            best = max(group, key=lambda j: (
                j.confidence,
                length_ratio(resp[j.orig_response_id].text,
                             resp[j.cf_response_id].text),
            ))
            examples.append(forward_example(best))
    else:
        raise ValueError(f"unknown export mode: {mode}")

    out = cfg["paths"]["dpo"]
    n = write_jsonl(out, examples)
    by_split = {s: sum(1 for e in examples if e.split == s)
                for s in ("train", "dev", "test")}
    n_fw = sum(1 for e in examples if e.direction == "forward")
    n_bw = sum(1 for e in examples if e.direction == "backward")
    print(f"mode={mode} dpo_examples={n} (forward={n_fw} backward={n_bw}, "
          f"accepted_pairs={len(accepted)}) splits={by_split} -> {out}")


if __name__ == "__main__":
    main()
