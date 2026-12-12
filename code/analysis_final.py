"""Final-report analysis on finished runs only (no GPU, no API calls).

  1. Paired bootstrap 95% intervals for student - teacher accuracy, per call type x training size
     -> results/ci_table.csv, results/fig_ci.pdf
  2. Ceiling check: does the student fail the same BFCL questions the teacher fails?
     -> results/error_overlap.csv
  3. Teacher-label filter and cost/latency summary
     -> results/cost_table.csv, results/label_filter.csv
  4. LaTeX tables for the report -> results/report_tables.tex

Inputs: results/bfcl/<run>.json (per-question failures for every student run),
        results/bfcl_teacher/score/**/BFCL_v4_<cat>_score.json (teacher, official BFCL CLI),
        results/modal_log.csv, data/teacher/cost_log.csv, data/teacher/labels.jsonl (optional).
Usage: python code/analysis_final.py
"""
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_poster import CATS, COLOR, LABEL, MARK, INK, MUTED, GRID, RES, ROOT  # noqa: E402

B, SEED = 10_000, 6180
TOTAL = {"simple_python": 400, "multiple": 200, "parallel": 200, "parallel_multiple": 200, "irrelevance": 240}


def teacher_correct():
    """{cat: bool array over question index}: True where the teacher's answer passed the checker."""
    out = {}
    for f in glob.glob(str(RES / "bfcl_teacher" / "score" / "**" / "*_score.json"), recursive=True):
        c = Path(f).name.replace("BFCL_v4_", "").replace("_score.json", "")
        if c not in CATS:
            continue
        with open(f) as fh:
            head = json.loads(fh.readline())
            failed = {json.loads(l)["id"] for l in fh if l.strip()}
        assert head["total_count"] == TOTAL[c]
        out[c] = ~to_mask(c, failed)
    return out


def to_mask(c, failed_ids):
    m = np.zeros(TOTAL[c], dtype=bool)
    for i in failed_ids:
        m[int(i.rsplit("_", 1)[1])] = True
    return m


def student_correct():
    """{(run_kind, size): {cat: [bool arrays, one per seed]}}; run_kind in natural/hard/base/fewshot."""
    runs = {}
    for f in sorted((RES / "bfcl").glob("*.json")):
        name = f.stem
        if name == "base":
            key = ("natural", 0)
        elif name == "fewshot3":
            key = ("fewshot", 0)
        elif m := re.fullmatch(r"([sh])(\d+)_seed\d+", name):
            key = ("natural" if m.group(1) == "s" else "hard", int(m.group(2)))
        else:
            continue  # pilots
        sc = json.loads(f.read_text())["scores"]
        for c in CATS:
            assert int(sc[c]["total"]) == TOTAL[c], (name, c)
            runs.setdefault(key, {}).setdefault(c, []).append(~to_mask(c, sc[c]["failed_ids"]))
    return runs


def bootstrap(runs, teach):
    rng = np.random.default_rng(SEED)
    idx = {c: rng.integers(0, TOTAL[c], size=(B, TOTAL[c])) for c in CATS}  # same resamples for every run
    rows = []
    for (kind, size), per in sorted(runs.items()):
        for c in CATS:
            s = np.mean(per[c], axis=0)  # per-question accuracy averaged over seeds
            d = s.astype(float) - teach[c]
            boot = d[idx[c]].mean(axis=1) * 100
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(kind=kind, size=size, cat=c, n_seeds=len(per[c]),
                             student=s.mean() * 100, teacher=teach[c].mean() * 100,
                             gap=d.mean() * 100, ci_lo=lo, ci_hi=hi))
    df = pd.DataFrame(rows)
    df.round(2).to_csv(RES / "ci_table.csv", index=False)
    return df


def overlap(runs, teach):
    """Among questions the teacher gets wrong vs right, how often does the student also get them wrong?"""
    rows = []
    for key in [("natural", 0), ("natural", 2500), ("natural", 94000)]:
        for c in CATS:
            t = teach[c]
            for k, s in enumerate(runs[key][c]):
                fail = ~s
                rows.append(dict(size=key[1], seed=k, cat=c, teacher_wrong=int((~t).sum()),
                                 fail_if_teacher_wrong=fail[~t].mean() * 100,
                                 fail_if_teacher_right=fail[t].mean() * 100))
    df = pd.DataFrame(rows).groupby(["size", "cat"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    df["ratio"] = df.fail_if_teacher_wrong / df.fail_if_teacher_right
    df.round(2).to_csv(RES / "error_overlap.csv", index=False)
    return df


def costs():
    log = pd.read_csv(RES / "modal_log.csv")
    ev = log[(log.kind == "eval") & (log.seconds > 0) & (log.name != "fewshot3")]
    n_q = sum(TOTAL.values())
    sec = ev.seconds.median()
    tl = pd.read_csv(ROOT / "data" / "teacher" / "cost_log.csv")
    tl = tl.drop_duplicates()
    per_label = tl.usd.sum() / tl.n.sum()
    sync = tl[tl["mode"] == "sync"]
    per_label_sync = sync.usd.sum() / sync.n.sum()
    tr = log[log.kind == "train"].drop_duplicates("name", keep="last")
    out = pd.DataFrame([
        dict(item="teacher labels: total requests labeled", value=int(tl.n.sum())),
        dict(item="teacher labels: total USD", value=round(tl.usd.sum(), 2)),
        dict(item="teacher USD per 1k calls, normal API", value=round(per_label_sync * 1000, 3)),
        dict(item="teacher USD per 1k calls, mixed batch+normal", value=round(per_label * 1000, 3)),
        dict(item="student BFCL eval wall seconds (median, incl. model load)", value=sec),
        dict(item="student USD per 1k calls (A100 at $2.10/h, incl. load)", value=round(sec / 3600 * 2.10 / n_q * 1000, 3)),
        dict(item="student seconds per call (incl. load)", value=round(sec / n_q, 3)),
        dict(item="GPU USD, all logged train+eval", value=round(log.est_usd.sum(), 2)),
        dict(item="train USD for 2.5k (median of seeds)", value=tr[tr.name.str.match(r"s2500_seed\d")].est_usd.median()),
        dict(item="train USD for 94k", value=tr[tr.name == "s94000_seed0"].est_usd.iloc[0]),
    ])
    out.to_csv(RES / "cost_table.csv", index=False)
    return out


def label_filter():
    p = ROOT / "data" / "teacher" / "labels.jsonl"
    if not p.exists():
        return None
    seen, rows = set(), []
    for line in open(p):
        r = json.loads(line)
        if r["rank"] in seen:
            continue
        seen.add(r["rank"])
        rows.append(dict(category=r["category"], ok=r["schema_ok"], reason=r["reason"].split(" ")[0] if r["reason"] else "",
                         no_call=not r["calls"]))
    df = pd.DataFrame(rows)
    tab = df.groupby("category").agg(n=("ok", "size"), kept=("ok", "sum"), no_call=("no_call", "sum"))
    tab.loc["all"] = tab.sum()
    tab["dropped"] = tab.n - tab.kept
    tab["dropped_pct"] = tab.dropped / tab.n * 100
    tab.round(2).to_csv(RES / "label_filter.csv")
    reasons = df[~df.ok].reason.value_counts()
    reasons.to_csv(RES / "label_filter_reasons.csv")
    return tab, reasons


def fig_ci(df):
    plt.rcParams.update({"font.size": 10})
    nat = df[df.kind == "natural"]
    sizes = sorted(nat["size"].unique())
    pos = {s: i for i, s in enumerate(sizes)}
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.0), sharey=True)
    for ax, c in zip(axes, CATS):
        d = nat[nat.cat == c].sort_values("size")
        xs = [pos[s] for s in d["size"]]
        ax.axhspan(-2, 2, color="#eeeeee", zorder=0)
        ax.axhline(0, color=MUTED, lw=1)
        ax.fill_between(xs, d.ci_lo, d.ci_hi, color=COLOR[c], alpha=0.22, lw=0)
        ax.plot(xs, d.gap, color=COLOR[c], marker=MARK[c], ms=5, lw=1.8, mec="white", mew=0.8)
        single = d.n_seeds == 1
        ax.plot(np.array(xs)[single.to_numpy()], d.gap[single], ls="none", marker=MARK[c], ms=5,
                mfc="white", mec=COLOR[c], mew=1.3)
        ax.set_title(LABEL[c], fontsize=11, color=INK)
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels(["0" if s == 0 else (f"{s // 1000}k" if s % 1000 == 0 else f"{s / 1000:g}k")
                            for s in sizes], fontsize=8, rotation=45)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Student $-$ teacher (points)")
    fig.supxlabel("Training examples written by the teacher", fontsize=10, y=0.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_ci.{ext}", dpi=250)
    plt.close(fig)


def fig_overlap(runs, teach):
    """Student failure rate on the questions the teacher gets wrong vs right, pooled over call types."""
    plt.rcParams.update({"font.size": 10})
    sizes = [0, 500, 1000, 2500, 5000, 10000, 30000, 94000]
    wrong, right = [], []
    for s in sizes:
        fw = fr = nw = nr = 0.0
        for c in CATS:
            t = teach[c]
            f = 1 - np.mean(runs[("natural", s)][c], axis=0)
            fw, nw = fw + f[~t].sum(), nw + (~t).sum()
            fr, nr = fr + f[t].sum(), nr + t.sum()
        wrong.append(fw / nw * 100)
        right.append(fr / nr * 100)
    x = range(len(sizes))
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ax.plot(x, wrong, color="#C8102E", marker="o", lw=2, label="questions the teacher gets wrong")
    ax.plot(x, right, color="#6b6b6b", marker="s", lw=2, ls="--", label="questions the teacher gets right")
    for i in (0, len(sizes) - 1):
        ax.text(i, wrong[i] + 3, f"{wrong[i]:.0f}%", ha="center", color="#C8102E", fontsize=9)
        ax.text(i, right[i] - 6, f"{right[i]:.0f}%", ha="center", color="#6b6b6b", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["0" if s == 0 else (f"{s // 1000}k" if s % 1000 == 0 else f"{s / 1000:g}k") for s in sizes])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Student fails (%)")
    ax.set_xlabel("Training examples written by the teacher")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_overlap.{ext}", dpi=250)
    plt.close(fig)
    return dict(zip(sizes, zip(wrong, right)))


def tex(ci, ov, filt):
    lab = lambda s: "0" if s == 0 else (f"{s // 1000}k" if s % 1000 == 0 else f"{s / 1000:g}k")
    nat = ci[ci.kind == "natural"]
    sizes = sorted(nat["size"].unique())
    L = ["% generated by code/analysis_final.py", "\\newcommand{\\GapCITable}{%",
         "\\begin{tabular}{l" + "r" * len(sizes) + "}", "\\toprule",
         "Call type & " + " & ".join(lab(s) for s in sizes) + "\\\\", "\\midrule"]
    for c in CATS:
        cells = []
        for s in sizes:
            r = nat[(nat.cat == c) & (nat["size"] == s)].iloc[0]
            sig = r.ci_hi < 0 or r.ci_lo > 0
            g = f"{r.gap:+.1f}"
            cells.append(("\\textbf{" + g + "}" if sig else g) + f"\\,{{\\tiny[{r.ci_lo:+.0f},{r.ci_hi:+.0f}]}}")
        L.append(f"{LABEL[c]} & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}}"]
    L += ["\\newcommand{\\OverlapTable}{%", "\\begin{tabular}{lrrrrrr}", "\\toprule",
          "& & \\multicolumn{2}{c}{Untrained} & \\multicolumn{2}{c}{2.5k} \\\\"
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
          "Call type & Teacher wrong & T wrong & T right & T wrong & T right\\\\", "\\midrule"]
    for c in CATS:
        a = ov[(ov.cat == c) & (ov["size"] == 0)].iloc[0]
        b = ov[(ov.cat == c) & (ov["size"] == 2500)].iloc[0]
        L.append(f"{LABEL[c]} & {int(a.teacher_wrong)} & {a.fail_if_teacher_wrong:.0f} & {a.fail_if_teacher_right:.0f}"
                 f" & {b.fail_if_teacher_wrong:.0f} & {b.fail_if_teacher_right:.0f}\\\\")
    L += ["\\bottomrule", "\\end{tabular}}"]
    (RES / "report_tables.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    teach, runs = teacher_correct(), student_correct()
    ci = bootstrap(runs, teach)
    pd.set_option("display.width", 200)
    print(ci.round(1).to_string(index=False))
    ov = overlap(runs, teach)
    print(ov.round(1).to_string(index=False))
    if (ROOT / "data" / "teacher" / "cost_log.csv").exists():
        print(costs().to_string(index=False))
    filt = label_filter()
    if filt:
        print(filt[0].round(1).to_string())
        print(filt[1].head(10).to_string())
    fig_ci(ci)
    print("pooled fail rate (teacher wrong, teacher right):", {k: tuple(round(v, 1) for v in vs) for k, vs in fig_overlap(runs, teach).items()})
    tex(ci, ov, filt)
    print("wrote ci_table.csv, error_overlap.csv, cost_table.csv, label_filter.csv, fig_ci.pdf, report_tables.tex")


def hard_table():
    """results/hard_table.tex: natural vs hard mix at 2.5k and 5k, mean +- s.d. over seeds."""
    rows = {}
    for f in (RES / "bfcl").glob("*.json"):
        m = re.fullmatch(r"([sh])(2500|5000)_seed\d+", f.stem)
        if not m:
            continue
        sc = json.loads(f.read_text())["scores"]
        for c in CATS:
            rows.setdefault((m.group(1), int(m.group(2)), c), []).append(float(sc[c]["accuracy"]) * 100)
    cell = lambda v: f"{np.mean(v):.1f}\\,$\\pm$\\,{np.std(v, ddof=1):.1f}"
    L = ["\\begin{tabular}{lrrrr}", "\\toprule",
         "Call type & 2.5k natural & 2.5k hard & 5k natural & 5k hard\\\\", "\\midrule"]
    for c in CATS:
        L.append(f"{LABEL[c]} & " + " & ".join(cell(rows[(k, n, c)]) for n in (2500, 5000) for k in "sh") + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (RES / "hard_table.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    hard_table()
