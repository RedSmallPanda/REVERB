from __future__ import annotations

import json
import pathlib

FB_DIR = pathlib.Path("upstream/FollowBench/data")
CF_FILE = pathlib.Path("upstream/CFBench/data/cfbench_data.json")
OUT = pathlib.Path("eval/inputs.jsonl")


RULE_BASED_SOURCE = {"E2E", "WIKIEVENTS", "CONLL2003",
                     "text_editing", "cnn_dailymail", "xsum", "samsum",
                     "gigaword", "arxiv",
                     "BBH_logical", "BBH_time", "self_made_space", "gsm_8k"}
CATEGORIES = ["content", "situation", "style", "format", "mixed"]


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    n_fb = n_cf = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for cat in CATEGORIES:
            data = json.load(open(FB_DIR / f"{cat}_constraints.json"))
            chains: dict[int, list] = {}
            for d in data:
                chains.setdefault(d["example_id"], []).append(d)
            for ex_id, rows in chains.items():
                rows.sort(key=lambda r: r["level"])
                evolve = [r["instruction"] for r in rows]
                for r in rows:
                    if r["level"] == 0 or r["source"] in RULE_BASED_SOURCE:
                        continue
                    if cat == "format" and ex_id in (22, 30):
                        continue
                    f.write(json.dumps({
                        "uid": f"fb_{cat}_{ex_id}_L{r['level']}",
                        "bench": "followbench",
                        "category": cat,
                        "source": r["source"],
                        "level": r["level"],
                        "prompt": r["instruction"],
                        "evolve": evolve[: r["level"] + 1],
                    }, ensure_ascii=False) + "\n")
                    n_fb += 1
        for d in json.load(open(CF_FILE)):
            f.write(json.dumps({
                "uid": f"cf_{d['idx']}",
                "bench": "cfbench",
                "split": d["split"],
                "prompt": d["prompt"],
                "gold": d.get("gold", ""),
                "criteria": d["criteria"],
            }, ensure_ascii=False) + "\n")
            n_cf += 1
    print(f"followbench soft subset: {n_fb}  |  cfbench: {n_cf}  -> {OUT}")


if __name__ == "__main__":
    main()
