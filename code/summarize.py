"""Collect BFCL scores into results/pilot_metrics.csv, group errors, and plot the learning curve.

Inputs: results/bfcl/<run>.json (student runs, from modal_app.eval_run) and
        results/bfcl_teacher/score/**/BFCL_v4_<cat>_score.json (teacher, official bfcl CLI).
Run names: base (0 examples), fewshot3 (3-shot prompt), s<N>_seed<k> (LoRA student on N examples).
"""
import collections
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CATS = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
LABEL = {"simple_python": "Simple", "multiple": "Multiple", "parallel": "Parallel",
         "parallel_multiple": "Parallel multiple", "irrelevance": "Irrelevance"}


def error_group(e: str) -> str:
    """Map a BFCL error_type to the proposal's error categories."""
    if "decoder_failed" in e:
        return "wrong format"
    if "irrelevance_error" in e:
        return "called a tool when none fits"
    if "wrong_count" in e:
        return "wrong number of calls"
    if "wrong_func_name" in e:
        return "wrong tool"
    if any(k in e for k in ("value_error", "type_error", "missing_required", "missing_optional",
                            "unexpected_param", "cannot_find_match")):
        return "wrong or missing argument"
    return "other"


def load():
    rows = []
    for f in glob.glob(str(RES / "bfcl_teacher" / "score" / "**" / "*_score.json"), recursive=True):
        cat = Path(f).name.replace("BFCL_v4_", "").replace("_score.json", "")
        if cat not in CATS:
            continue
        with open(f) as fh:
            h = json.loads(fh.readline())
            errs = [json.loads(l).get("error_type", "") for l in fh if l.strip()]
        rows.append(dict(run="teacher", size=None, seed=None, category=cat, accuracy=h["accuracy"],
                         correct=h["correct_count"], total=h["total_count"],
                         **collections.Counter(error_group(e) for e in errs)))
    for f in sorted((RES / "bfcl").glob("*.json")):
        r = json.loads(f.read_text())
        m = re.match(r"s(\d+)_seed(\d+)", r["name"])
        size = 0 if r["name"] == "base" else (int(m.group(1)) if m else None)
        seed = int(m.group(2)) if m else None
        for cat, v in r["scores"].items():
            if cat in CATS:
                rows.append(dict(run=r["name"], size=size, seed=seed, category=cat, accuracy=v["accuracy"],
                                 correct=v["correct"], total=v["total"],
                                 **collections.Counter(error_group(e) for e in v["error_types"])))
    return pd.DataFrame(rows).fillna({"size": -1})


def main():
    df = load()
    for c in ["wrong format", "wrong tool", "wrong or missing argument", "wrong number of calls",
              "called a tool when none fits", "other"]:
        if c not in df:
            df[c] = 0
    df = df.fillna(0)
    df.to_csv(RES / "pilot_metrics.csv", index=False)
    piv = df.pivot_table(index="run", columns="category", values="accuracy").mul(100).round(1)[CATS]
    print(piv.rename(columns=LABEL).to_string())

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), sharey=False)
    cur = df[df["run"].str.match(r"^(base|s\d+_seed\d+)$")].copy()
    for ax, cat in zip(axes, CATS):
        d = cur[cur.category == cat].groupby("size")["accuracy"].mean().sort_index()
        xs = [max(s, 100) for s in d.index]  # plot 0 examples at x=100 on the log axis
        ax.plot(xs, d.values * 100, "o-", color="#1F5FA8", label="student (LoRA)")
        t = df[(df.run == "teacher") & (df.category == cat)]["accuracy"]
        if len(t):
            ax.axhline(t.iloc[0] * 100, ls="--", color="#5F6368", label="teacher")
        fs = df[(df.run == "fewshot3") & (df.category == cat)]["accuracy"]
        if len(fs):
            ax.scatter([100], [fs.iloc[0] * 100], marker="x", color="#C0392B", zorder=3, label="3-shot prompt")
        ax.set_xscale("log")
        ax.set_xticks([100, 500, 2500])
        ax.set_xticklabels(["0", "500", "2.5k"])
        ax.set_title(LABEL[cat])
        ax.set_xlabel("training examples")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("BFCL accuracy (%)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Pilot (1 seed): student accuracy vs. training examples, BFCL non-live", fontsize=11)
    fig.tight_layout()
    fig.savefig(RES / "pilot_curve.png", dpi=200)
    print("wrote", RES / "pilot_metrics.csv", "and", RES / "pilot_curve.png")


if __name__ == "__main__":
    main()
