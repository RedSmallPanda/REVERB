from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tqdm import tqdm

sys.path.insert(0, "src")
from reverb.client import ChatClient

DEFAULT_JUDGE = "local:Qwen/Qwen3.5-397B-A17B-FP8"

JUDGE_TMPL = '''
我想让你扮演一个质量评估器的角色。你需要结合 [用户指令],[参考答案],[模型答案],[考察点]对于模型答案进行评估,按照0或1打分.
具体而言:[参考答案]和[模型答案]都是对[用户指令]的回复,[考察点]中定义了模型答案应该满足、需要被考察的点。你需要严格按照[考察点]中的每条考察点，对[于模型答案]进行打分。如果完全满足则为1，如果不满足则为0.
需要注意: [参考答案]如果为空,则[考察点]的满足不考虑[参考答案].
输出格式: 1.严格按照[考察点]中的考察点的顺序,每行输出一条，行与行之间使用"\\n\\n"切割;
        2.每行首先输出[考察点]中对应内容，然后用'\\t'分割，在后面输出对应[评估打分],0或1。
        3.请直接输出你的评估,不要输出其他任何内容。

[用户指令]: {prompt}

[参考答案]: {gold}

[模型答案]: {response}

[评估标准]: {criteria}

[你的评估]:
'''


def psr_of(criteria, scores, parsing):
    csr = round(float(np.mean(scores)), 2) if scores else 0.0
    isr = 0 if csr < 1 else 1
    if parsing == "-1":
        psr = 0
    elif parsing == "0":
        psr = 1 if csr > 0.8 else 0
    else:
        primary = [scores[i] for i, c in enumerate(criteria) if c[1] == "主需"]
        secondary = [scores[i] for i, c in enumerate(criteria) if c[1] == "次需"]
        if 0 in primary:
            psr = 0
        elif not primary and len(secondary) == len(scores):
            psr = 1 if csr > 0.8 else 0
        elif len(primary) == len(scores):
            psr = 1
        else:
            psr = 1 if (0.5 + 0.5 * round(float(np.mean(secondary)), 2)) > 0.8 else 0
    return csr, isr, psr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--judge", default=DEFAULT_JUDGE)
    ap.add_argument("--suffix", default="",
                    help="结果文件名后缀,如 _q397(避免覆盖)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    inputs = [json.loads(l) for l in open("eval/inputs.jsonl", encoding="utf-8")]
    resps = {json.loads(l)["uid"]: json.loads(l)["response"]
             for l in open(f"eval/responses_{args.tag}.jsonl", encoding="utf-8")}
    tasks = [r for r in inputs if r["bench"] == "cfbench" and r["uid"] in resps]
    print(f"judging {len(tasks)} cfbench items")

    client = ChatClient("data/raw/api_cache")

    def judge(r):
        crit_text = "\n\n".join(c[0] for c in r["criteria"])
        prompt = JUDGE_TMPL.format(prompt=r["prompt"], gold=r.get("gold", ""),
                                   response=resps[r["uid"]], criteria=crit_text)
        try:
            out = client.chat(args.judge, [{"role": "user", "content": prompt}],
                              temperature=0.0, max_tokens=2048)
        except Exception as e:
            print(f"[judge failed] {r['uid']}: {e}")
            return r, None
        scores = []
        for line in out["text"].strip().split("\n"):
            if "\t" in line:
                tail = line.rsplit("\t", 1)[1].strip()
                if tail in ("0", "1"):
                    scores.append(float(tail))
        if len(scores) == len(r["criteria"]):
            parsing = "1"
        elif scores:
            parsing = "0"
        else:
            parsing, scores = "-1", [0.0]
        return r, psr_of(r["criteria"], scores, parsing)

    agg = {"easy": [], "hard": [], "full": []}
    n_fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r, scored in tqdm(pool.map(judge, tasks), total=len(tasks)):
            if scored is None:
                n_fail += 1
                continue
            csr, isr, psr = scored
            agg[r["split"]].append((csr, isr, psr))
            agg["full"].append((csr, isr, psr))
    if n_fail:
        print(f"judge failures skipped: {n_fail}")

    print(f"\n=== CFBench ({args.tag}) ===")
    print(f"{'Set':<7}{'CSR':>7}{'ISR':>7}{'PSR':>7}{'N':>6}")
    result = {}
    for name in ("easy", "hard", "full"):
        arr = np.array(agg[name])
        result[name] = dict(zip(("CSR", "ISR", "PSR"), arr.mean(axis=0).round(3)))
        print(f"{name:<7}{result[name]['CSR']:>7.3f}{result[name]['ISR']:>7.3f}"
              f"{result[name]['PSR']:>7.3f}{len(arr):>6}")
    json.dump(result, open(f"eval/cf_result_{args.tag}{args.suffix}.json", "w"),
              indent=1, default=float)


if __name__ == "__main__":
    main()
