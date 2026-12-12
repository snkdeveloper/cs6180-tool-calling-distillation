"""Count BFCL-style call categories in argilla/apigen-function-calling.

Usage: python category_counts.py <path to train-00000-of-00001.parquet> <output .md>

Categories (from the reference answer and the tool list given with each request):
  simple             1 call,  1 tool offered
  multiple           1 call,  >=2 tools offered
  parallel           >=2 calls, all to the same tool, only that 1 tool offered
  parallel_same_tool >=2 calls, all to the same tool, but >=2 tools offered
                     (no exact BFCL match; reported separately)
  parallel_multiple  >=2 calls to >=2 different tools
  irrelevance        no call; tools offered but none fits   (BFCL irrelevance)
  no_tools_given     no call; empty tool list                (not tested by BFCL)
  missing_params     no call; a tool fits but the request lacks required info
                     (not BFCL irrelevance)
  invalid            an answer calls a tool name that is not in the tool list
"""
import collections
import json
import sys

import pandas as pd

NEG = {
    "The query cannot be answered with the provided tools.": "irrelevance",
    "The query cannot be answered, no tools were provided.": "no_tools_given",
    "The given question lacks the parameters required by the function.": "missing_params",
}
ORDER = ["simple", "multiple", "parallel", "parallel_same_tool", "parallel_multiple",
         "irrelevance", "no_tools_given", "missing_params", "invalid"]


def tool_names(tools_json):
    names = []
    for t in json.loads(tools_json):
        if "function" in t:          # OpenAI-style (Synth-APIGen rows)
            names.append(t["function"]["name"])
        else:                        # flat (xLAM rows)
            names.append(t["name"])
    return names


def classify(answers, tools_json):
    if answers in NEG:
        return NEG[answers]
    calls = json.loads(answers)
    names = tool_names(tools_json)
    called = [c["name"] for c in calls]
    if not calls:
        return "irrelevance" if names else "no_tools_given"
    if any(n not in names for n in called):
        return "invalid"
    if len(calls) == 1:
        return "simple" if len(names) == 1 else "multiple"
    if len(set(called)) == 1:
        return "parallel" if len(names) == 1 else "parallel_same_tool"
    return "parallel_multiple"


def main(parquet, out_md):
    df = pd.read_parquet(parquet)
    df["source"] = df["origin"].map({"xLAM": "xLAM-60k", "distilabel": "Synth-APIGen"})
    df["category"] = [classify(a, t) for a, t in zip(df["answers"], df["tools"])]
    tab = pd.crosstab(df["category"], df["source"]).reindex(ORDER, fill_value=0)
    tab["total"] = tab.sum(axis=1)
    pct = (tab.div(tab.sum(axis=0), axis=1) * 100).round(1)
    calls = collections.Counter()
    for cat, a in zip(df["category"], df["answers"]):
        if cat in ("parallel", "parallel_same_tool", "parallel_multiple"):
            calls[min(len(json.loads(a)), 5)] += 1
    lines = [f"# Category counts: argilla/apigen-function-calling ({len(df):,} rows)", "",
             "| category | " + " | ".join(tab.columns) + " |",
             "|---|" + "---:|" * len(tab.columns)]
    for cat in ORDER:
        cells = [f"{tab.loc[cat, c]:,} ({pct.loc[cat, c]}%)" for c in tab.columns]
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines.append("| **total** | " + " | ".join(f"{tab[c].sum():,}" for c in tab.columns) + " |")
    lines += ["", "Calls per multi-call answer (5 = 5 or more): "
              + ", ".join(f"{k}: {v:,}" for k, v in sorted(calls.items()))]
    open(out_md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
