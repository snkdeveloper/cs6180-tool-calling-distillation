"""Launch long train+score runs that keep going if this Mac sleeps, and collect them later.

  python code/detached.py launch --name s30000_seed0 --data train_30000.jsonl --seed 0
  python code/detached.py collect          # fetch every finished detached run into results/
Needs the app deployed once: modal deploy code/modal_app.py   (redeploy after editing modal_app.py)
State: results/detached_calls.json
"""
import argparse
import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parent))
from modal_app import CFG, ROOT, _log, vol  # noqa: E402

STATE = ROOT / "results" / "detached_calls.json"


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "collect"])
    ap.add_argument("--name")
    ap.add_argument("--data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    st = load()
    if a.action == "launch":
        with vol.batch_upload(force=True) as up:
            up.put_file(str(ROOT / "data" / "train" / a.data), f"/data/{a.data}")
        fn = modal.Function.from_name("fc-distill", "pipeline")
        call = fn.spawn(a.name, a.data, a.seed, CFG)
        st[a.name] = {"call_id": call.object_id, "data": a.data, "seed": a.seed, "done": False}
        STATE.write_text(json.dumps(st, indent=1))
        print("launched", a.name, call.object_id)
        return
    for name, info in st.items():
        if info["done"]:
            continue
        try:
            out = modal.FunctionCall.from_id(info["call_id"]).get(timeout=0)
        except TimeoutError:
            print("still running:", name)
            continue
        except Exception as e:  # pipeline died after scoring (old bug): recover scores from the volume
            print(f"{name}: pipeline raised {type(e).__name__}; recovering scores from the volume")
            ev = modal.Function.from_name("fc-distill", "fetch_scores").remote(name)
            if not ev["scores"]:
                print("  no scores on the volume; run failed:", name)
                continue
            n = sum(1 for _ in open(ROOT / "data" / "train" / info["data"]))
            out = {"train": {"seconds": 60 + 0.18 * n * CFG["epochs"] / 2, "n": n, "train_loss": float("nan"),
                             "truncated": "?"}, "eval": ev}
        tr, ev = out["train"], out["eval"]
        (ROOT / "results" / "bfcl" / f"{name}.json").write_text(json.dumps(ev, indent=1))
        _log("train", name, tr["seconds"], f"n={tr['n']} loss={tr['train_loss']:.4f} truncated={tr['truncated']} detached{' est-time' if tr['train_loss'] != tr['train_loss'] else ''}")
        _log("eval", name, ev["seconds"], "detached")
        info["done"] = True
        print("collected", name, {c: round(v["accuracy"] * 100, 1) for c, v in ev["scores"].items()})
    STATE.write_text(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
