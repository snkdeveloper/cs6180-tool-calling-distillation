"""Build student training files from teacher labels.

For size N: the first N requests in pool rank order whose teacher reply passed the schema check.
Each line: {"rank", "category", "prompt", "completion"}. The prompt is built by BFCL's own
QwenFCHandler._format_prompt, so training prompts match BFCL test prompts exactly.

Usage: python make_train.py 500 2500     -> data/train/train_500.jsonl, train_2500.jsonl
       python make_train.py --mix hard 2500 5000 -> train_hard_2500.jsonl, ... (upsampling ablation:
                                          fixed category shares HARD_MIX, rank order within category,
                                          so smaller sets are nested in larger ones)
       python make_train.py --fewshot    -> code/fewshot_demos.json (3 demos for the 3-shot baseline)
"""
import json
import sys
from pathlib import Path

import pandas as pd
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

sys.path.insert(0, str(Path(__file__).parent))
from bfcl_register import FEWSHOT_FILE, tool_call_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HARD_MIX = {"parallel": 0.20, "parallel_same_tool": 0.20, "parallel_multiple": 0.20, "irrelevance": 0.10,
            "simple": 0.15, "multiple": 0.15}


def load_labels():
    lab = {}
    for line in open(ROOT / "data" / "teacher" / "labels.jsonl"):
        r = json.loads(line)
        lab.setdefault(r["rank"], r)  # first label per rank wins
    return lab


def reply(lab):
    return tool_call_text(lab["calls"]) if lab["calls"] else lab["content"].strip()


def main(args):
    pool = pd.read_parquet(ROOT / "data" / "pool.parquet").set_index("rank")
    lab = load_labels()
    ok = [r for r in sorted(lab) if lab[r]["schema_ok"]]
    if args == ["--fewshot"]:
        # held-out demos: last labeled ranks, never inside the pilot subsets; one per call shape
        want, demos = ["simple", "parallel_multiple", "irrelevance"], []
        for c in want:
            r = next(r for r in reversed(ok) if pool.loc[r, "category"] == c
                     and (bool(lab[r]["calls"]) == (c != "irrelevance")))
            demos.append({"rank": int(r), "query": pool.loc[r, "query"],
                          "functions": json.loads(pool.loc[r, "functions"]), "reply": reply(lab[r])})
        FEWSHOT_FILE.write_text(json.dumps(demos, indent=1))
        print("wrote", FEWSHOT_FILE, [d["rank"] for d in demos])
        return
    out = ROOT / "data" / "train"
    out.mkdir(parents=True, exist_ok=True)
    mix = None
    if args[:2] == ["--mix", "hard"]:
        mix, args = "hard", args[2:]
    for n in map(int, args):
        if mix:
            chosen = []
            for c, share in HARD_MIX.items():
                k = round(share * n)
                rs = [r for r in ok if pool.loc[r, "category"] == c][:k]
                if len(rs) < k:
                    raise SystemExit(f"only {len(rs)} labeled {c} requests, need {k} for hard mix at {n}")
                chosen += rs
            chosen = sorted(chosen)[:n]
            name = f"train_hard_{n}.jsonl"
        else:
            if len(ok) < n:
                raise SystemExit(f"only {len(ok)} schema-checked labels, need {n}")
            chosen, name = ok[:n], f"train_{n}.jsonl"
        with open(out / name, "w") as f:
            for r in chosen:
                row = pool.loc[r]
                prompt = QwenFCHandler._format_prompt(
                    None, [{"role": "user", "content": row["query"]}], json.loads(row["functions"]))
                f.write(json.dumps({"rank": int(r), "category": row["category"], "prompt": prompt,
                                    "completion": reply(lab[r]) + "<|im_end|>"}) + "\n")
        print(f"{name}: {len(chosen)} examples (ranks {chosen[0]}..{chosen[-1]})")


if __name__ == "__main__":
    main(sys.argv[1:])
