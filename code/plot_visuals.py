"""Extra poster/slide visuals, all from project data (re-run any time; uses finished runs only):
  fig_funnel.pdf   data pipeline counts (from data/prep_report.md)
  fig_mix.pdf      call-type mix of every nested training size (from data/pool.parquet)
  fig_curves.pdf   accuracy vs training examples, one panel per call type, teacher + 3-shot marked
  fig_errors.pdf   why parallel calls fail: error composition, untrained vs trained vs teacher
  fig_upsample.pdf irrelevance accuracy: natural mix vs hard (upsampled) mix at the same size
  fig_heatmap.pdf  gap to the teacher (student - teacher, points) per call type x training size
Palette: dataviz reference slots 1-6 (validated; contrast WARN -> labels on every series/segment).
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_poster import CATS, COLOR, LABEL, MARK, INK, MUTED, GRID, RES, ROOT, teacher_acc, student_runs  # noqa: E402

POOL_COLOR = {"simple": COLOR["simple_python"], "multiple": COLOR["multiple"], "parallel": COLOR["parallel"],
              "parallel_multiple": COLOR["parallel_multiple"], "irrelevance": COLOR["irrelevance"],
              "parallel_same_tool": "#008a17"}
POOL_LABEL = {"simple": "Simple", "multiple": "Multiple", "parallel": "Parallel",
              "parallel_same_tool": "Parallel (others offered)", "parallel_multiple": "Parallel multiple",
              "irrelevance": "Irrelevance"}
NURED = "#C8102E"


def save(fig, name, tight=True):
    if tight:
        fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"{name}.{ext}", dpi=250)
    plt.close(fig)


def fig_funnel():
    rep = (ROOT / "data" / "prep_report.md").read_text()
    pats = [r"Loaded ([\d,]+) rows", r"Kept categories .*?: ([\d,]+) rows", r"names; ([\d,]+) left",
            r"exact duplicate queries; ([\d,]+) left", r"\(token_set_ratio >= 90\); ([\d,]+) left"]
    nums = [int(re.search(p, rep).group(1).replace(",", "")) for p in pats]
    labels = ["Public requests\n(xLAM-60k + Synth-APIGen)", "Usable call types", "Valid tool schemas",
              "Duplicates removed", "Test near-copies removed"]
    labels = ["Public requests", "Usable call types", "Valid tool schemas", "No duplicates", "No test near-copies"]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    for i, (n, lab) in enumerate(zip(nums, labels)):
        w = n / nums[0]
        ax.barh(i, w, left=(1 - w) / 2, height=0.72, color=NURED if i == len(nums) - 1 else "#9e9e9e")
        ax.text(0.5, i, f"{n:,}", ha="center", va="center", color="white", fontsize=28, weight="bold")
        ax.text(1.03, i, lab, va="center", fontsize=24, color=INK)
    ax.set_xlim(0, 2.0)
    ax.invert_yaxis()
    ax.axis("off")
    save(fig, "fig_funnel")


def fig_mix():
    pool = pd.read_parquet(ROOT / "data" / "pool.parquet", columns=["category"])
    sizes = [500, 1000, 2500, 5000, 10000, 30000, 94000]  # 94k = planned largest size
    order = ["simple", "multiple", "parallel", "parallel_same_tool", "parallel_multiple", "irrelevance"]
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.98, bottom=0.40)
    for i, s in enumerate(sizes):
        sh = pool["category"].iloc[:s].value_counts(normalize=True)
        left = 0
        for c in order:
            w = sh.get(c, 0)
            ax.barh(i, w, left=left, height=0.7, color=POOL_COLOR[c], edgecolor="white", linewidth=2,
                    label=POOL_LABEL[c].replace("\n", " ") if i == 0 else None)
            left += w
        ax.text(-0.02, i, f"{s / 1000:g}k" if s >= 1000 else str(s), ha="right", va="center", fontsize=24, color=INK)
    ax.set_xlim(-0.15, 1)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("Share of call types per size")
    ax.tick_params(axis="x", labelsize=20)
    ax.legend(loc="upper center", bbox_to_anchor=(0.43, -0.3), ncol=2, frameon=False, fontsize=20)
    save(fig, "fig_mix", tight=False)


def fig_curves():
    t, df = teacher_acc(), student_runs()
    g = df.groupby(["cat", "size"])["acc"].agg(["mean", "std", "count"]).reset_index()
    fs = json.loads((RES / "bfcl" / "fewshot3.json").read_text())["scores"]
    sizes = sorted(g["size"].unique())
    x = {s: (200 if s == 0 else s) for s in sizes}
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.9), sharey=True)
    axes = axs.ravel()
    for ax, c in zip(axes, CATS):
        d = g[g.cat == c].sort_values("size")
        err = np.where(d["count"] > 1, d["std"].fillna(0), 0)
        ax.axhline(t[c], color=INK, ls="--", lw=2.5)
        ax.text(x[sizes[0]], t[c] + 1.2, f"teacher {t[c]:.0f}", fontsize=19, color=INK)
        ax.errorbar([x[s] for s in d["size"]], d["mean"], yerr=err, color=COLOR[c], marker=MARK[c], ms=12,
                    lw=3.5, capsize=6, mec="white", mew=2)
        ax.scatter([x[sizes[0]]], [fs[c]["accuracy"] * 100], marker="X", s=260, color=MUTED, zorder=4)
        ax.set_title(LABEL[c], fontsize=26, color=INK, pad=8)
        ax.set_xscale("log")
        ax.set_xticks([x[s] for s in sizes])
        show = {0: "0", 1000: "1k", 10000: "10k", 94000: "94k"}  # every size gets a tick; label a readable subset
        ax.set_xticklabels([show.get(int(s), "") for s in sizes], fontsize=18)
        ax.minorticks_off()
        ax.set_ylim(50, 95)
        ax.grid(axis="y", color=GRID, lw=1)
    fig.supylabel("BFCL accuracy (%)", fontsize=24, color=INK)
    key = axes[5]
    key.axis("off")
    key.plot([], [], color=INK, ls="--", lw=2.5, label="Teacher (ceiling)")
    key.errorbar([], [], yerr=[], color=MUTED, marker="o", ms=11, lw=3.5, capsize=6, label="Student (mean ± s.d.)")
    key.scatter([], [], marker="X", s=220, color=MUTED, label="3 examples in prompt")
    key.legend(loc="center", frameon=False, fontsize=20)
    fig.supxlabel("Training examples written by the teacher (log scale; 0 = untrained)", fontsize=22, color=INK)
    save(fig, "fig_curves")


def fig_errors():
    runs = {"Untrained": ["base"], "2.5k trained": [f"s2500_seed{k}" for k in range(3)], "Teacher": None}
    groups = {"wrong # of calls": NURED, "wrong arguments": "#6b6b6b", "other": "#bdbdbd"}

    def grp(e):
        if "wrong_count" in e:
            return "wrong # of calls"
        if any(k in e for k in ("value_error", "type_error", "missing", "unexpected", "cannot_find_match")):
            return "wrong arguments"
        return "other"
    rows = {}
    for lab, names in runs.items():
        if names is None:
            import glob
            f = glob.glob(str(RES / "bfcl_teacher" / "score" / "**" / "BFCL_v4_parallel_score.json"), recursive=True)[0]
            errs = [[json.loads(l).get("error_type", "") for l in list(open(f))[1:] if l.strip()]]
        else:
            errs = [json.loads((RES / "bfcl" / f"{n}.json").read_text())["scores"]["parallel"]["error_types"]
                    for n in names if (RES / "bfcl" / f"{n}.json").exists()]
        rows[lab] = {k: np.mean([sum(grp(e) == k for e in es) for es in errs]) / 2 for k in groups}  # % of 200
    fig, ax = plt.subplots(figsize=(9, 5.0))
    for i, (lab, r) in enumerate(rows.items()):
        left = 0
        for k, col in groups.items():
            ax.barh(i, r[k], left=left, color=col, height=0.66, edgecolor="white", linewidth=2,
                    label=k if i == 0 else None)
            if r[k] >= 4:
                ax.text(left + r[k] / 2, i, f"{r[k]:.0f}%", ha="center", va="center", color="white", fontsize=26,
                        weight="bold")
            left += r[k]
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(list(rows), fontsize=26)
    ax.invert_yaxis()
    ax.set_xlabel("Parallel test calls wrong (%)", fontsize=26)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.36), ncol=3, frameon=False, fontsize=22, columnspacing=1.0, handlelength=1.2)
    save(fig, "fig_errors")


def _irr(pattern):
    import glob
    v = [json.loads(Path(f).read_text())["scores"]["irrelevance"]["accuracy"] * 100
         for f in sorted(glob.glob(str(RES / "bfcl" / f"{pattern}.json")))]
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def fig_upsample():
    t = teacher_acc()["irrelevance"]
    bars = [("Untrained", "base", "#bdbdbd"),
            ("2.5k\nnormal", "s2500_seed*", "#6b6b6b"), ("2.5k\nhard mix", "h2500_seed*", NURED),
            ("5k\nnormal", "s5000_seed*", "#6b6b6b"), ("5k\nhard mix", "h5000_seed*", NURED),
            ("94k\nnormal", "s94000_seed*", "#6b6b6b")]
    xs = [0, 1.4, 2.4, 3.8, 4.8, 6.2]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for x, (lab, pat, col) in zip(xs, bars):
        m, sd = _irr(pat)
        ax.bar(x, m, width=0.82, color=col, yerr=sd if sd else None, capsize=6,
               error_kw={"lw": 2.5, "ecolor": INK})
        ax.text(x, 50.8, f"{m:.0f}", ha="center", va="bottom", color="white", fontsize=26, weight="bold")
    ax.axhline(t, color=INK, ls="--", lw=2.5)
    ax.text(6.6, t + 0.8, f"teacher {t:.0f}", ha="right", fontsize=20, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars], fontsize=18)
    ax.set_ylim(50, 88)
    ax.set_ylabel("Irrelevance accuracy (%)", fontsize=22)
    ax.tick_params(axis="y", labelsize=18)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    save(fig, "fig_upsample")


def fig_heatmap():
    """Diverging: red = below the teacher, neutral at 0, blue = at/above. Every cell is labelled (no colour-only reading)."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    t, df = teacher_acc(), student_runs()
    g = df.groupby(["cat", "size"])["acc"].mean()
    sizes = sorted(df["size"].unique())
    gap = np.array([[g[(c, s)] - t[c] for s in sizes] for c in CATS])
    cmap = LinearSegmentedColormap.from_list("gap", [NURED, "#f4c7cd", "#f7f7f7", "#bcd7f5", "#257de0"])
    norm = TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25)
    fig, ax = plt.subplots(figsize=(13, 4.0))
    ax.imshow(gap, cmap=cmap, norm=norm, aspect="auto")
    for i in range(gap.shape[0]):
        for j in range(gap.shape[1]):
            v, r = gap[i, j], int(np.round(gap[i, j]))
            rgb = cmap(norm(v))[:3]
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            ax.text(j, i, f"{r:+d}" if r else "0", ha="center", va="center", fontsize=24,
                    color="white" if lum < 0.45 else INK, weight="bold")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels(["untrained" if s == 0 else f"{s / 1000:g}k" for s in sizes], fontsize=21)
    ax.set_yticks(range(len(CATS)))
    ax.set_yticklabels([LABEL[c] for c in CATS], fontsize=22)
    ax.set_xticks(np.arange(-0.5, len(sizes)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CATS)), minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Training examples written by the teacher", fontsize=21, color=INK)
    save(fig, "fig_heatmap")


if __name__ == "__main__":
    fig_funnel(); fig_mix(); fig_curves(); fig_errors(); fig_upsample(); fig_heatmap()
    print("wrote fig_funnel, fig_mix, fig_curves, fig_errors, fig_upsample, fig_heatmap")
