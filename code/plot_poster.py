"""Poster/slide figures (vector PDF + PNG):
  results/fig_gap.pdf    gap to the teacher (points) vs training examples, one line per call type
  results/fig_agree.pdf  teacher training labels: agreement with the dataset's reference tool choice
Also writes results/teacher_agreement.csv. Uses only finished runs, so it can be re-run any time.
Palette: dataviz reference categorical slots 1-5 (validated: CVD PASS, contrast WARN -> every
series carries a marker shape and a direct label, so color is never the only cue).
"""
import collections
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CATS = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
LABEL = {"simple_python": "Simple", "multiple": "Multiple", "parallel": "Parallel",
         "parallel_multiple": "Parallel multiple", "irrelevance": "Irrelevance"}
COLOR = dict(zip(CATS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
MARK = dict(zip(CATS, ["o", "s", "^", "D", "v"]))
INK, MUTED, GRID = "#1a1a1a", "#5f6368", "#d9d9d9"
plt.rcParams.update({"font.family": "Arial", "font.size": 27, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def teacher_acc():
    out = {}
    for f in glob.glob(str(RES / "bfcl_teacher" / "score" / "**" / "*_score.json"), recursive=True):
        c = Path(f).name.replace("BFCL_v4_", "").replace("_score.json", "")
        if c in CATS:
            out[c] = json.loads(open(f).readline())["accuracy"] * 100
    return out


def student_runs():
    rows = []
    for f in (RES / "bfcl").glob("*.json"):
        name = f.stem
        m = re.fullmatch(r"s(\d+)_seed(\d+)", name)
        if name != "base" and not m:
            continue
        size = 0 if name == "base" else int(m.group(1))
        for c, v in json.loads(f.read_text())["scores"].items():
            if c in CATS:
                rows.append({"size": size, "cat": c, "acc": v["accuracy"] * 100})
    return pd.DataFrame(rows)


def fig_gap(figsize=(13, 6.4), out="fig_gap"):
    t, df = teacher_acc(), student_runs()
    g = df.groupby(["cat", "size"])["acc"].agg(["mean", "std", "count"]).reset_index()
    sizes = sorted(g["size"].unique())
    x = {s: (200 if s == 0 else s) for s in sizes}  # 0 examples drawn at 200 on the log axis
    fig, ax = plt.subplots(figsize=figsize)
    ax.axhspan(-2, 2, color="#eeeeee", zorder=0)
    ax.axhline(0, color=MUTED, lw=1.5, zorder=1)
    ax.text(x[sizes[-1]] * 1.04, 1.0, "within 2 pts\nof teacher", color=MUTED, fontsize=22, va="center")
    ends = []
    for c in CATS:
        d = g[g.cat == c].sort_values("size")
        gap = t[c] - d["mean"].to_numpy()
        xs = [x[s] for s in d["size"]]
        err = np.where(d["count"].to_numpy() > 1, d["std"].fillna(0).to_numpy(), 0)
        ax.errorbar(xs, gap, yerr=err, color=COLOR[c], marker=MARK[c], ms=12, lw=3, capsize=6,
                    mec="white", mew=2, label=LABEL[c], zorder=3)
        ends.append([xs[-1], gap[-1], c])
    ends.sort(key=lambda e: e[1])  # direct labels at line ends; keep line order, push overlaps apart
    min_gap = 3.0
    for _ in range(200):  # symmetric relaxation: each too-close pair moves apart equally
        moved = False
        for i in range(1, len(ends)):
            d = ends[i][1] - ends[i - 1][1]
            if d < min_gap:
                ends[i - 1][1] -= (min_gap - d) / 2
                ends[i][1] += (min_gap - d) / 2
                moved = True
        if not moved:
            break
    for xe, ye, c in ends:
        ax.text(xe * 1.12, ye, LABEL[c], color=INK, fontsize=24, va="center")
    ax.set_xscale("log")
    ax.set_xticks([x[s] for s in sizes])
    ax.set_xticklabels(["0" if s == 0 else (f"{s // 1000}k" if s >= 1000 and s % 1000 == 0 else
                        (f"{s / 1000:g}k" if s >= 1000 else str(s))) for s in sizes])
    ax.minorticks_off()
    ax.set_xlim(150, x[sizes[-1]] * 3.2)
    ax.set_xlabel("Training examples written by the teacher (log scale)")
    ax.set_ylabel("Gap to teacher (points)")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), frameon=False, fontsize=22, ncol=3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"{out}.{ext}", dpi=250)
    plt.close(fig)
    return g, t


def agreement():
    raw = pd.read_parquet(ROOT / "data" / "raw" / "data" / "train-00000-of-00001.parquet", columns=["answers"])
    seen, tot, same = set(), collections.Counter(), collections.Counter()
    for line in open(ROOT / "data" / "teacher" / "labels.jsonl"):
        r = json.loads(line)
        if r["rank"] in seen:
            continue
        seen.add(r["rank"])
        try:
            ref = [c["name"] for c in json.loads(raw.answers.iloc[r["row_id"]])]
        except (json.JSONDecodeError, TypeError):
            ref = []  # irrelevance rows store a sentence: no call is correct
        tot[r["category"]] += 1
        same[r["category"]] += sorted(c["name"] for c in r["calls"]) == sorted(ref)
    tab = pd.DataFrame({"n": tot, "same_tools": same}).assign(pct=lambda d: d.same_tools / d.n * 100)
    tab.to_csv(RES / "teacher_agreement.csv")
    return tab


def fig_agree(tab):
    order = ["simple", "multiple", "parallel", "parallel_same_tool", "parallel_multiple", "irrelevance"]
    names = {"simple": "Simple", "multiple": "Multiple", "parallel": "Parallel",
             "parallel_same_tool": "Parallel (same tool)", "parallel_multiple": "Parallel multiple",
             "irrelevance": "Irrelevance"}
    tab = tab.reindex([o for o in order if o in tab.index])
    fig, ax = plt.subplots(figsize=(13, 4.2))
    cols = ["#C8102E" if i == "irrelevance" else "#9e9e9e" for i in tab.index]
    ax.barh([names[i] for i in tab.index], tab["pct"], color=cols, height=0.62)
    for i, v in enumerate(tab["pct"]):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=26, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Teacher picks the same tools as the reference answer (%)")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_agree.{ext}", dpi=250)
    plt.close(fig)


def write_tex(g, t, tab):
    """results/poster_table.tex (tabular rows) and results/poster_numbers.tex (macros) for LaTeX."""
    sizes = sorted(s for s in g["size"].unique() if s > 0)
    big = max(sizes)
    mid = 2500 if 2500 in sizes else sizes[0]

    def cell(c, s):
        d = g[(g.cat == c) & (g["size"] == s)]
        if d.empty:
            return "--"
        m, sd, n = d["mean"].iloc[0], d["std"].iloc[0], d["count"].iloc[0]
        return f"{m:.1f}" + (f"\\,$\\pm$\\,{sd:.1f}" if n > 1 and not np.isnan(sd) else "")

    def lab(s):
        return f"{s // 1000}k" if s % 1000 == 0 else f"{s / 1000:g}k"
    cols = [0, mid] + ([big] if big != mid else [])
    lines = ["\\begin{tabular}{l" + "r" * (len(cols) + 1) + "}", "\\toprule",
             "Call type & " + " & ".join("Untrained" if s == 0 else f"{lab(s)} examples" for s in cols)
             + " & Teacher\\\\", "\\midrule"]
    for c in CATS:
        lines.append(f"{LABEL[c]} & " + " & ".join(cell(c, s) for s in cols) + f" & {t[c]:.1f}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (RES / "poster_table.tex").write_text("\n".join(lines) + "\n")
    nseeds = int(g[g["size"] == mid]["count"].max())

    def gap(c, s):
        d = g[(g.cat == c) & (g["size"] == s)]
        return t[c] - d["mean"].iloc[0]
    macros = {
        "MidSize": lab(mid), "BigSize": lab(big), "NSeedsMid": str(nseeds),
        "GapSimpleMid": f"{gap('simple_python', mid):.1f}", "GapMultipleMid": f"{gap('multiple', mid):.1f}",
        "GapParallelBase": f"{gap('parallel', 0):.0f}", "GapParallelMid": f"{gap('parallel', mid):.0f}",
        "GapParMultMid": f"{gap('parallel_multiple', mid):.0f}",
        "IrrBase": f"{g[(g.cat == 'irrelevance') & (g['size'] == 0)]['mean'].iloc[0]:.0f}",
        "IrrMid": f"{g[(g.cat == 'irrelevance') & (g['size'] == mid)]['mean'].iloc[0]:.0f}",
        "IrrTeacher": f"{t['irrelevance']:.0f}",
        "TeacherIrrAgree": f"{tab.loc['irrelevance', 'pct']:.0f}",
        "TeacherIrrWrong": f"{100 - tab.loc['irrelevance', 'pct']:.0f}",
        "TeacherOtherAgree": f"{tab.drop('irrelevance')['same_tools'].sum() / tab.drop('irrelevance')['n'].sum() * 100:.0f}",
        "NLabels": f"{int(tab['n'].sum()):,}".replace(",", "{,}"),
        "NStudentRuns": str(len([p for p in (RES / "bfcl").glob("*.json") if re.fullmatch(r"[sh]\d+_seed\d+", p.stem)])),
    }
    (RES / "poster_numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    tpl = ROOT / "M2" / "script_template.md"
    if tpl.exists():  # fill the video script with the same numbers the slides show
        txt = tpl.read_text()
        for k, v in macros.items():
            txt = txt.replace(f"[{k}]", v.replace("{,}", ","))
        (ROOT / "M2" / "script.md").write_text(txt)


if __name__ == "__main__":
    g, t = fig_gap()
    fig_gap(figsize=(10.5, 7.2), out="fig_gap_slide")  # same data, larger text relative to size
    print(g.assign(gap=lambda d: d.cat.map(t) - d["mean"]).round(1).to_string(index=False))
    tab = agreement()
    print(tab.round(1).to_string())
    fig_agree(tab)
    write_tex(g, t, tab)
    print("wrote fig_gap, fig_agree, teacher_agreement.csv, poster_table.tex, poster_numbers.tex")
