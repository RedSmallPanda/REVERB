# REVERB

REVERB builds preference data for *soft* instruction constraints (writing style, situation, content scope) without relying on unverifiable LLM-judge labels. It

1. **Constrains** — attaches 1–5 soft constraints to seed tasks;
2. **Reverses** — flips exactly one constraint into its semantic opposite, producing a mirrored prompt pair whose preference labels are fixed by construction;
3. **Samples & Recovers** — generates responses for both prompts and keeps a pair only if a blind judge can *recover* the reversed constraint from the two responses alone, a test with a known answer;
4. **Exports** — turns accepted pairs into DPO training examples (one example per prompt, `n+1` per source prompt).

A single open-weight model (Qwen3.5-397B-A17B) plays every role, so the whole dataset is produced without any closed-source API. Judging errors reduce the yield, they never flip a label.

## Repository layout

```
src/reverb/
  s01_ingest.py             # load and filter seed tasks
  s02_add_constraints.py    # progressively attach soft constraints
  s03_reverse.py            # flip one constraint into its opposite (+ self-check)
  s04_sample_and_recover.py # adaptive paired sampling + back-translation check
  s05_export_dpo.py         # n+1 export of accepted pairs to DPO format
  prompts.py                # all pipeline prompt templates
  matching.py               # blind matcher (description -> candidate constraint)
  client.py                 # cached chat client for an OpenAI-compatible endpoint
  config.py, schemas.py
scripts/
  run_pipeline.sh           # stages s01-s05 in order
  train_dpo.py              # LoRA + DPO training on the exported pairs
  eval_build_inputs.py      # FollowBench / CFBench evaluation inputs
  eval_generate.py          # greedy generation for evaluation
  eval_judge_fb.py          # FollowBench judging (HSR / SSR)
  eval_judge_cf.py          # CFBench judging (CSR / ISR / PSR)
configs/reverb.yaml         # main pipeline configuration
```

## Setup

```bash
pip install -r requirements.txt
```

The pipeline talks to any OpenAI-compatible endpoint. For the paper we served the generator locally:

```bash
vllm serve Qwen/Qwen3.5-397B-A17B-FP8 --tensor-parallel-size 4 --max-model-len 16384
export VLLM_BASE_URL=http://localhost:8000/v1
```

Seeds: download `seed_data.jsonl` (1,500 instruction tasks) from the [Step-by-Step Mastery repository](https://github.com/Rainier-rq/FollowSoftConstraint) and place it at `data/seed_data.jsonl`.

## Build the data

```bash
bash scripts/run_pipeline.sh configs/reverb.yaml
```

Every stage is resumable: all LLM calls are cached on disk, so re-running never re-issues completed requests. With the paper configuration the funnel is

| Stage | Count |
|---|---|
| Constrained prompts | 2,898 |
| Candidate constraints | 8,664 |
| Valid flips after self-check | 7,470 |
| Accepted by the recovery check | 5,373 |
| Exported DPO examples | 7,949 |

## Train

```bash
python scripts/train_dpo.py --data data/dpo.jsonl \
    --output checkpoints/qwen3.5-9b-reverb-dpo --model Qwen/Qwen3.5-9B
python scripts/train_dpo.py --data data/dpo.jsonl \
    --output checkpoints/llama3.1-8b-reverb-dpo --model NousResearch/Meta-Llama-3.1-8B-Instruct
```

## Evaluate

Clone [FollowBench](https://github.com/YJiangcm/FollowBench) and [CFBench](https://github.com/PKU-Baichuan-MLSystemLab/CFBench) into `upstream/`, then:

```bash
python scripts/eval_build_inputs.py
python scripts/eval_generate.py --tag reverb --adapter checkpoints/qwen3.5-9b-reverb-dpo
python scripts/eval_judge_fb.py --tag reverb --judge <judge-model>
python scripts/eval_judge_cf.py --tag reverb --judge <judge-model>
```

`--judge` accepts any model reachable through the configured endpoint (`local:<hf-model>`). In the paper, benchmark responses are scored with Claude Sonnet 4.6 using the benchmarks' official judging prompts, identically for every compared system.
