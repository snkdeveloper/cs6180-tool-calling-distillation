"""Run many train -> evaluate jobs on Modal concurrently; skip runs that already have results.

  python code/run_sweep.py --sizes 500 1000 2500 --seeds 0 1 2              # natural mix: s<N>_seed<k>
  python code/run_sweep.py --sizes 2500 5000 --seeds 0 1 2 --mix hard      # ablation:    h<N>_seed<k>
Training files must already exist in data/train/ (built by make_train.py).
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parent))
from modal_app import CFG, ROOT, _log, app, evaluate, train, vol  # noqa: E402


def one(name, data_file, seed):
    tr = train.remote(name, data_file, seed, CFG)
    _log("train", name, tr["seconds"], f"n={tr['n']} loss={tr['train_loss']:.4f} truncated={tr['truncated']}")
    ev = evaluate.remote(name)
    (ROOT / "results" / "bfcl" / f"{name}.json").write_text(json.dumps(ev, indent=1))
    _log("eval", name, ev["seconds"])
    return name, {c: round(v["accuracy"] * 100, 1) for c, v in ev["scores"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--mix", default="natural", choices=["natural", "hard"])
    a = ap.parse_args()
    prefix = "s" if a.mix == "natural" else "h"
    jobs = []
    for n in a.sizes:
        data_file = f"train_{n}.jsonl" if a.mix == "natural" else f"train_hard_{n}.jsonl"
        if not (ROOT / "data" / "train" / data_file).exists():
            raise SystemExit(f"missing data/train/{data_file}; run make_train.py first")
        for k in a.seeds:
            name = f"{prefix}{n}_seed{k}"
            if (ROOT / "results" / "bfcl" / f"{name}.json").exists():
                print("skip (done):", name)
                continue
            jobs.append((name, data_file, k))
    if not jobs:
        return
    with vol.batch_upload(force=True) as up:
        for df in sorted({j[1] for j in jobs}):
            up.put_file(str(ROOT / "data" / "train" / df), f"/data/{df}")
    with modal.enable_output(), app.run():
        with ThreadPoolExecutor(len(jobs)) as ex:
            for name, acc in ex.map(lambda j: one(*j), jobs):
                print("DONE", name, acc, flush=True)


if __name__ == "__main__":
    main()
