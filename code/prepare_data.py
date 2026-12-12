"""Phase A step 1: build the training-request pool and nested, stratified size subsets.

Output (FinalProject/data/):
  pool.parquet   one row per usable request, in sampling order (column `rank`):
                 row_id, source, category, query, functions (BFCL-style JSON, what the student sees),
                 oai_tools (OpenAI tools JSON, what the teacher sees), name_map (sanitized -> original)
  prep_report.md counts at every filtering step, BFCL near-copies removed, category shares per size

Usage: python prepare_data.py
"""
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "data_audit"))
from category_counts import classify  # noqa: E402  (reuse the audited classifier)

from bfcl_eval.constants.enums import ModelStyle  # noqa: E402
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI  # noqa: E402
from bfcl_eval.model_handler.utils import convert_to_tool  # noqa: E402
import bfcl_eval  # noqa: E402

SEED = 6180
SIZES = [500, 1_000, 2_500, 5_000, 10_000, 30_000, 100_000]
KEEP = {"simple", "multiple", "parallel", "parallel_same_tool", "parallel_multiple", "irrelevance"}
BFCL_CATS = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
NAME_OK = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

# xLAM flat type strings -> BFCL ("Gorilla") type vocabulary, which is what BFCL test tools use
def xlam_type(t: str):
    t = (t or "str").replace(", optional", "").strip()
    base = t.split("[")[0].strip().lower()
    m = {"str": "string", "string": "string", "int": "integer", "integer": "integer",
         "float": "float", "number": "float", "bool": "boolean", "boolean": "boolean",
         "list": "array", "tuple": "tuple", "set": "array", "dict": "dict", "any": "any"}
    out = {"type": m.get(base, "string")}
    if out["type"] == "array" and "[" in t:
        inner = t[t.index("[") + 1 : t.rindex("]")].split(",")[0].strip().lower()
        out["items"] = {"type": m.get(inner.split("[")[0], "string")}
    return out


# JSON-Schema (Synth-APIGen) -> BFCL vocabulary, recursively
def js_to_gorilla(s: dict):
    s = copy.deepcopy(s)
    t = s.get("type")
    if t == "object":
        s["type"] = "dict"
    elif t == "number":
        s["type"] = "float"
    elif isinstance(t, list):  # e.g. ["string","null"]
        s["type"] = {"object": "dict", "number": "float"}.get(t[0], t[0])
    if "properties" in s:
        s["properties"] = {k: js_to_gorilla(v) for k, v in s["properties"].items()}
        for v in s["properties"].values():
            v.setdefault("description", "")  # BFCL's converter appends to it
    if "items" in s and isinstance(s["items"], dict):
        s["items"] = js_to_gorilla(s["items"])
    return s


def to_bfcl_functions(tools_json: str):
    out = []
    for t in json.loads(tools_json):
        if "function" in t:  # Synth-APIGen, OpenAI style
            f = t["function"]
            params = js_to_gorilla(f.get("parameters") or {"type": "object", "properties": {}})
            params["type"] = "dict"
            params.setdefault("properties", {})
            params.setdefault("required", [])
            out.append({"name": f["name"], "description": f.get("description", ""), "parameters": params})
        else:  # xLAM flat
            props, req = {}, []
            for p, spec in (t.get("parameters") or {}).items():
                d = xlam_type(spec.get("type", "str"))
                d["description"] = spec.get("description", "")
                if "default" in spec and spec["default"] not in ("", None):
                    d["default"] = spec["default"]
                props[p] = d
                if "optional" not in str(spec.get("type", "")) and "default" not in spec:
                    req.append(p)
            out.append({"name": t["name"], "description": t.get("description", ""),
                        "parameters": {"type": "dict", "properties": props, "required": req}})
    return out


def main():
    DATA.mkdir(exist_ok=True)
    rep = ["# Data preparation report", ""]
    pq = hf_hub_download("argilla/apigen-function-calling", "data/train-00000-of-00001.parquet",
                         repo_type="dataset", local_dir=DATA / "raw")
    df = pd.read_parquet(pq)
    df["row_id"] = np.arange(len(df))
    df["source"] = df["origin"].map({"xLAM": "xLAM-60k", "distilabel": "Synth-APIGen"})
    df["category"] = [classify(a, t) for a, t in zip(df["answers"], df["tools"])]
    rep += [f"- Loaded {len(df):,} rows."]
    df = df[df["category"].isin(KEEP)].copy()
    rep += [f"- Kept categories {sorted(KEEP)}: {len(df):,} rows (dropped no_tools_given, missing_params, invalid)."]

    funcs, tools, maps, bad = [], [], [], 0
    for tj in df["tools"]:
        try:
            f = to_bfcl_functions(tj)
            oai = convert_to_tool(f, GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
            names = [o["function"]["name"] for o in oai]
        except (KeyError, TypeError, AttributeError):  # schema BFCL's converter cannot handle
            names = None
        if names is None or not all(NAME_OK.match(n) for n in names) or len(set(names)) != len(names):
            bad += 1
            funcs.append(None); tools.append(None); maps.append(None)
            continue
        funcs.append(json.dumps(f)); maps.append(json.dumps({o["function"]["name"]: x["name"] for o, x in zip(oai, f)}))
        tools.append(json.dumps(oai))
    df["functions"], df["oai_tools"], df["name_map"] = funcs, tools, maps
    df = df[df["functions"].notna()].copy()
    rep += [f"- Dropped {bad:,} rows whose tools BFCL's converter cannot handle or whose names are not valid OpenAI function names; {len(df):,} left."]
    df = df.drop_duplicates("query").copy()
    rep += [f"- Dropped exact duplicate queries; {len(df):,} left."]

    # BFCL near-copy removal
    bq = []
    for c in BFCL_CATS:
        for line in open(Path(bfcl_eval.__file__).parent / "data" / f"BFCL_v4_{c}.json"):
            e = json.loads(line)
            bq.append(e["question"][0][-1]["content"] if isinstance(e["question"][0], list) else e["question"][0]["content"])
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()
    qn = [norm(q) for q in df["query"]]
    bn = [norm(q) for q in bq]
    m = process.cdist(qn, bn, scorer=fuzz.token_set_ratio, score_cutoff=90, workers=-1, dtype=np.uint8)
    hit = (m >= 90).any(axis=1)
    ex = [(df["query"].iloc[i], bq[int(np.argmax(m[i]))]) for i in np.where(hit)[0][:5]]
    df = df[~hit].copy()
    rep += [f"- Removed {int(hit.sum()):,} near-copies of the {len(bq):,} BFCL non-live questions "
            f"(token_set_ratio >= 90); {len(df):,} left.", "", "Examples of removed near-copies:"]
    rep += [f"  - train: {a[:120]!r}  |  BFCL: {b[:120]!r}" for a, b in ex]

    # nested stratified order: interleave each shuffled category stratum by fractional rank
    rng = np.random.default_rng(SEED)
    keys = np.empty(len(df))
    cats = df["category"].to_numpy()
    for c in np.unique(cats):
        idx = np.where(cats == c)[0]
        perm = rng.permutation(len(idx))
        keys[idx[perm]] = (np.arange(len(idx)) + rng.random()) / len(idx)
    df = df.iloc[np.argsort(keys, kind="stable")].reset_index(drop=True)
    df["rank"] = np.arange(len(df))
    out = df[["rank", "row_id", "source", "category", "query", "functions", "oai_tools", "name_map"]]
    out.to_parquet(DATA / "pool.parquet", index=False)

    shares = df["category"].value_counts(normalize=True)
    sizes = [s for s in SIZES if s <= len(df)]
    tab = pd.DataFrame({s: df["category"].iloc[:s].value_counts(normalize=True) * 100 for s in sizes}).round(1)
    tab.insert(0, "pool", (shares * 100).round(1))
    rep += ["", f"## Category share (%) in the pool and in each nested subset (pool = {len(df):,} rows)", "",
            tab.to_markdown(), "", f"Largest size that fits: {max(sizes):,}. Seed {SEED}."]
    (DATA / "prep_report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
