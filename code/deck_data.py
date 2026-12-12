"""Export the numbers the PowerPoint deck charts use -> results/deck_data.json (re-run to refresh)."""
import json
import re

import numpy as np

from plot_poster import CATS, LABEL, RES, ROOT, student_runs, teacher_acc
from plot_visuals import fig_errors  # noqa: F401  (same error grouping as the poster)


def parallel_errors():
    import glob

    def grp(e):
        if "wrong_count" in e:
            return "wrong # of calls"
        if any(k in e for k in ("value_error", "type_error", "missing", "unexpected", "cannot_find_match")):
            return "wrong arguments"
        return "other"
    runs = {"Untrained": ["base"], "2.5k trained": [f"s2500_seed{k}" for k in range(3)], "Teacher": None}
    out = {}
    for lab, names in runs.items():
        if names is None:
            f = glob.glob(str(RES / "bfcl_teacher" / "score" / "**" / "BFCL_v4_parallel_score.json"), recursive=True)[0]
            errs = [[json.loads(l).get("error_type", "") for l in list(open(f))[1:] if l.strip()]]
        else:
            errs = [json.loads((RES / "bfcl" / f"{n}.json").read_text())["scores"]["parallel"]["error_types"]
                    for n in names if (RES / "bfcl" / f"{n}.json").exists()]
        out[lab] = {k: round(float(np.mean([sum(grp(e) == k for e in es) for es in errs])) / 2, 1)
                    for k in ("wrong # of calls", "wrong arguments", "other")}
    return out


def upsample():
    import glob

    def irr(pat):
        v = [json.loads(open(f).read())["scores"]["irrelevance"]["accuracy"] * 100
             for f in sorted(glob.glob(str(RES / "bfcl" / f"{pat}.json")))]
        return round(float(np.mean(v)), 1)
    bars = [("Untrained", "base"), ("2.5k normal", "s2500_seed*"), ("2.5k hard mix", "h2500_seed*"),
            ("5k normal", "s5000_seed*"), ("5k hard mix", "h5000_seed*"), ("94k normal", "s94000_seed*")]
    return {"labels": [b[0] for b in bars], "values": [irr(p) for _, p in bars]}


def main():
    t, df = teacher_acc(), student_runs()
    g = df.groupby(["cat", "size"])["acc"].agg(["mean", "std", "count"]).reset_index()
    sizes = sorted(int(s) for s in g["size"].unique())
    fs = json.loads((RES / "bfcl" / "fewshot3.json").read_text())["scores"]
    curves = {}
    for c in CATS:
        d = g[g.cat == c].set_index("size")
        curves[c] = {"label": LABEL[c], "teacher": round(t[c], 1), "fewshot": round(fs[c]["accuracy"] * 100, 1),
                     "mean": [round(float(d.loc[s, "mean"]), 1) for s in sizes],
                     "sd": [round(float(d.loc[s, "std"]), 1) if d.loc[s, "count"] > 1 else 0.0 for s in sizes]}
    macros = dict(re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}$", (RES / "poster_numbers.tex").read_text(), re.M))
    macros = {k: v.replace("{,}", ",") for k, v in macros.items()}
    n_runs = len([p for p in (RES / "bfcl").glob("*.json") if re.fullmatch(r"[sh]\d+_seed\d+", p.stem)])
    out = {"sizes": sizes, "size_labels": ["0" if s == 0 else (f"{s / 1000:g}k") for s in sizes],
           "curves": curves, "parallel_errors": parallel_errors(), "upsample": upsample(), "numbers": macros, "n_student_runs": n_runs}
    (RES / "deck_data.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("sizes", "n_student_runs")}), "->", RES / "deck_data.json")


if __name__ == "__main__":
    main()
