from __future__ import annotations

import argparse
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from .client import ChatClient
from .config import load_config, read_jsonl, write_jsonl
from .prompts import JUDGE_DIFF
from .matching import length_ratio, run_matcher
from .schemas import (FlipRecord, GenResponse, JudgeVerdict, PairJudgment)


def generate_one(client: ChatClient, model: str, gcfg: dict, flip: FlipRecord,
                 side: str, k: int) -> GenResponse:
    prompt_text = (flip.original_prompt if side == "original"
                   else flip.counterfactual_prompt)
    resp = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt_text}],
        temperature=gcfg["temperature"], max_tokens=gcfg["max_tokens"],
        sample_index=k,
    )
    out_tokens = resp.get("usage", {}).get("output_tokens", 0)
    return GenResponse(
        response_id=f"{flip.flip_id}_{'orig' if side == 'original' else 'cf'}_r{k}",
        flip_id=flip.flip_id, side=side, sample_index=k, model=model,
        temperature=gcfg["temperature"], text=resp["text"].strip(),
        truncated=out_tokens >= gcfg["max_tokens"],
    )


def judge_pair(client: ChatClient, judge_model: str, jcfg: dict,
               flip: FlipRecord, orig: GenResponse, cf: GenResponse,
               unchanged: list[str], distractors: list[str],
               rng: random.Random) -> PairJudgment:
    pj = PairJudgment(
        candidate_id=f"{flip.flip_id}_o{orig.sample_index}_x{cf.sample_index}",
        flip_id=flip.flip_id,
        orig_response_id=orig.response_id, cf_response_id=cf.response_id,
    )
    jf = client.chat(judge_model, [{"role": "user", "content":
        JUDGE_DIFF.format(response_a=orig.text, response_b=cf.text)}],
        temperature=jcfg["temperature"], max_tokens=128)
    pj.judge_forward = JudgeVerdict(description=jf["text"].strip(), order="orig_first")
    pj.match_forward = run_matcher(
        client, judge_model, pj.judge_forward.description,
        target=flip.original_constraint, others=unchanged,
        distractors=distractors, rng=rng,
        temperature=jcfg["temperature"], n_votes=jcfg["n_votes"])
    if not pj.match_forward.selected_is_target:
        return pj

    jb = client.chat(judge_model, [{"role": "user", "content":
        JUDGE_DIFF.format(response_a=cf.text, response_b=orig.text)}],
        temperature=jcfg["temperature"], max_tokens=128)
    pj.judge_backward = JudgeVerdict(description=jb["text"].strip(), order="cf_first")
    pj.match_backward = run_matcher(
        client, judge_model, pj.judge_backward.description,
        target=flip.flipped_constraint, others=unchanged,
        distractors=distractors, rng=rng,
        temperature=jcfg["temperature"], n_votes=jcfg["n_votes"])
    pj.recovered = pj.match_backward.selected_is_target
    pj.confidence = min(pj.match_forward.confidence, pj.match_backward.confidence)
    if pj.recovered and pj.confidence >= jcfg["min_confidence"]:
        pj.accepted = True
    return pj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    flips = [f for f in read_jsonl(cfg["paths"]["flips"], FlipRecord) if f.flip_valid]
    flips_by_id = {f.flip_id: f for f in flips}
    all_constraints = sorted({f.original_constraint for f in flips})


    valid_ids = set(flips_by_id)
    old_responses: list[GenResponse] = []
    old_judgments: list[PairJudgment] = []
    if os.path.exists(cfg["paths"]["responses"]):
        old_responses = [r for r in read_jsonl(cfg["paths"]["responses"], GenResponse)
                         if r.flip_id in valid_ids]
    if os.path.exists(cfg["paths"]["judgments"]):
        old_judgments = [j for j in read_jsonl(cfg["paths"]["judgments"], PairJudgment)
                         if j.flip_id in valid_ids]
    done_ids = {r.flip_id for r in old_responses}
    todo = [f for f in flips if f.flip_id not in done_ids]
    print(f"artifact resume: {len(done_ids)} flips reused, {len(todo)} to process")

    client = ChatClient(cfg["api"]["cache_dir"], region=cfg["api"].get("region"))
    gen_model, judge_model = cfg["models"]["generator"], cfg["models"]["judge"]
    gcfg, jcfg = cfg["generation"], cfg["judge"]
    max_k = gcfg["k"]
    rng = random.Random(cfg["seeds"]["random_seed"])

    base_seed = cfg["seeds"]["random_seed"]
    workers = cfg["api"].get("workers", 8)

    def process_flip(flip: FlipRecord):
        rng = random.Random(f"{base_seed}:{flip.flip_id}")
        siblings = [f for f in flips
                    if f.prompt_id == flip.prompt_id and f.flip_id != flip.flip_id]
        unchanged = [s.original_constraint for s in siblings][:3]
        distr_pool = [c for c in all_constraints
                      if c not in unchanged
                      and c not in (flip.original_constraint, flip.flipped_constraint)]

        f_responses: list[GenResponse] = []
        f_judgments: list[PairJudgment] = []
        origs: list[GenResponse] = []
        cfs: list[GenResponse] = []
        for k in range(max_k):
            o_new = generate_one(client, gen_model, gcfg, flip, "original", k)
            c_new = generate_one(client, gen_model, gcfg, flip, "counterfactual", k)
            f_responses.extend([o_new, c_new])

            combos = ([(o_new, c) for c in cfs] + [(o, c_new) for o in origs]
                      + [(o_new, c_new)])
            origs.append(o_new)
            cfs.append(c_new)

            cands = [(length_ratio(o.text, c.text), o, c) for o, c in combos
                     if o.text and c.text and o.text != c.text
                     and not o.truncated and not c.truncated]
            cands = [t for t in cands if t[0] >= jcfg["min_length_ratio"]]
            cands.sort(key=lambda t: -t[0])
            for _, o, c in cands:
                distractors = rng.sample(distr_pool, k=min(2, len(distr_pool)))
                pj = judge_pair(client, judge_model, jcfg, flip, o, c,
                                unchanged, distractors, rng)
                f_judgments.append(pj)
                if pj.accepted:
                    return f_responses, f_judgments
        return f_responses, f_judgments


    n_resp = write_jsonl(cfg["paths"]["responses"], old_responses)
    n_judg = write_jsonl(cfg["paths"]["judgments"], old_judgments)
    n_accepted = sum(1 for j in old_judgments if j.accepted)
    with open(cfg["paths"]["responses"], "a", encoding="utf-8") as fresp, \
         open(cfg["paths"]["judgments"], "a", encoding="utf-8") as fjudg, \
         ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_flip, f): f for f in todo}
        n_failed = 0
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc="adaptive generate+filter"):
            try:
                f_resp, f_judg = fut.result()
            except Exception as e:
                n_failed += 1
                print(f"[flip failed] {futures[fut].flip_id}: {e}")
                continue
            for r in f_resp:
                fresp.write(r.model_dump_json() + "\n")
            for j in f_judg:
                fjudg.write(j.model_dump_json() + "\n")
            fresp.flush()
            fjudg.flush()
            n_resp += len(f_resp)
            n_judg += len(f_judg)
            n_accepted += sum(1 for j in f_judg if j.accepted)

    print(f"flips={len(flips)} failed={n_failed} accepted={n_accepted} "
          f"generations={n_resp} (avg {n_resp/max(len(flips),1):.1f}/flip) "
          f"judged_pairs={n_judg} -> {cfg['paths']['responses']}, "
          f"{cfg['paths']['judgments']}")


if __name__ == "__main__":
    main()
