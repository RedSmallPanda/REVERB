from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

sys.path.insert(0, "src")
from reverb.client import ChatClient

DEFAULT_JUDGE = "local:Qwen/Qwen3.5-397B-A17B-FP8"

CAT_WORD = {
    "content": "content constraint",
    "situation": "situation constraint (information to describe the situation/background)",
    "style": "style constraint",
    "format": "format constraint",
    "mixed": "constraint",
}


def evaluation_prompt(cat: str, evolve: list[str], answer: str) -> str:
    word = CAT_WORD[cat]
    level = len(evolve) - 1
    if level == 1:
        p = (f"Given an initial instruction, we add one {word} and obtain the "
             f"final instruction with 1 additional constraint.\n\n"
             f"#Initial Instruction#\n{evolve[0]}\n\n"
             f"#Initial Instruction + 1 constraint#\n{evolve[1]}\n\n"
             f"#Answer of Initial Instruction + 1 constraint#\n{answer}\n\n"
             "#System#\n1) Please identify the 1 added constraint.\n"
             "2) Please descriminate if the #Answer of Initial Instruction + 1 "
             "constraint# satisfies the 1 added constraint.\n"
             "3) In the final line, only output a Python LIST with 1 element "
             "('YES' or 'NO') indicating whether the answer satisfies the 1 added constraint.")
    else:
        p = (f"Given an initial instruction, we add one {word} per time and obtain "
             f"the final instruction with {level} additional constraints.\n\n"
             f"#Initial Instruction#\n{evolve[0]}\n\n"
             f"#Initial Instruction + 1 constraint#\n{evolve[1]}\n\n")
        for i in range(2, level + 1):
            p += f"#Initial Instruction + {i} constraints#\n{evolve[i]}\n\n"
        p += (f"#Answer of Initial Instruction + {level} constraints#\n{answer}\n\n"
              f"#System#\n1) Please identify all {level} added constraints.\n"
              f"2) For the {level} added constraints, discriminate if the #Answer of "
              f"Initial Instruction + {level} constraints# satisfies each constraint.\n"
              f"3) In the final line, only output a Python LIST with {level} elements "
              "('YES' or 'NO') indicating whether the answer satisfies each constraint.")
    return p


def parse_generation(generation: str, level: int):
    try:
        satisfy = generation.strip("```").strip().split("\n")[-1]
        if level == 1:
            if "YES" in satisfy:
                return 1, 1.0
            if "NO" in satisfy:
                return 0, 0.0
            return None
        m = re.search(r"\[.*\]", satisfy)
        if not m:
            return None
        lst = eval(m.group())
        if len(lst) != level:
            return None
        n_true = sum(1 for x in lst if x == "YES")
        return int(n_true == level), n_true / level
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--judge", default=DEFAULT_JUDGE)
    ap.add_argument("--suffix", default="",
                    help="结果文件名后缀,如 _q397(避免覆盖)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    inputs = {json.loads(l)["uid"]: json.loads(l)
              for l in open("eval/inputs.jsonl", encoding="utf-8")}
    resps = {json.loads(l)["uid"]: json.loads(l)["response"]
             for l in open(f"eval/responses_{args.tag}.jsonl", encoding="utf-8")}
    tasks = [r for r in inputs.values()
             if r["bench"] == "followbench" and r["uid"] in resps]
    print(f"judging {len(tasks)} followbench items")

    client = ChatClient("data/raw/api_cache")

    def judge(r):
        prompt = evaluation_prompt(r["category"], r["evolve"], resps[r["uid"]])
        try:
            out = client.chat(args.judge, [{"role": "user", "content": prompt}],
                              temperature=0.0, max_tokens=1024)
        except Exception as e:
            print(f"[judge failed] {r['uid']}: {e}")
            return r, None
        return r, parse_generation(out["text"], r["level"])


    cells = defaultdict(lambda: [0, 0.0, 0])
    n_fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r, parsed in tqdm(pool.map(judge, tasks), total=len(tasks)):
            if parsed is None:
                n_fail += 1
                continue
            hard, soft = parsed
            s = cells[(r["level"], r["category"])]
            s[0] += hard; s[1] += soft; s[2] += 1

    def report(name: str, cats: set[str] | None):
        picked = {k: v for k, v in cells.items() if cats is None or k[1] in cats}
        print(f"\n--- {name} ---")
        print(f"{'Level':<7}{'HSR':>8}{'SSR':>8}{'N':>6}")
        out, hs, ss, ns = {}, 0.0, 0.0, 0
        for lv in sorted({k[0] for k in picked}):
            h = sum(v[0] for k, v in picked.items() if k[0] == lv)
            s_ = sum(v[1] for k, v in picked.items() if k[0] == lv)
            n = sum(v[2] for k, v in picked.items() if k[0] == lv)
            print(f"L{lv:<6}{h/n*100:>8.1f}{s_/n*100:>8.1f}{n:>6}")
            out[f"L{lv}"] = {"HSR": h / n, "SSR": s_ / n, "n": n}
            hs += h; ss += s_; ns += n
        print(f"{'Avg':<7}{hs/ns*100:>8.1f}{ss/ns*100:>8.1f}{ns:>6}")
        out["Avg"] = {"HSR": hs / ns, "SSR": ss / ns, "n": ns}
        return out

    print(f"\n=== FollowBench soft subset ({args.tag}) — parse failures: {n_fail} ===")
    result = {

        "all_llm_eval": report("口径A:全部 LLM 评审条目 (470)", None),

        "css_only": report("口径B:仅 content/situation/style (330)",
                           {"content", "situation", "style"}),

        "by_category": {},
    }
    for cat in sorted({k[1] for k in cells}):
        h = sum(v[0] for k, v in cells.items() if k[1] == cat)
        s_ = sum(v[1] for k, v in cells.items() if k[1] == cat)
        n = sum(v[2] for k, v in cells.items() if k[1] == cat)
        result["by_category"][cat] = {"HSR": h / n, "SSR": s_ / n, "n": n}
        print(f"[类别] {cat:<10} HSR={h/n*100:5.1f}  SSR={s_/n*100:5.1f}  N={n}")
    json.dump(result, open(f"eval/fb_result_{args.tag}{args.suffix}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
