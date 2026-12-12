"""Phase A step 2: label training requests with the teacher (gpt-4o-mini-2024-07-18).

The teacher sees each request exactly as BFCL's OpenAI FC handler would show it: no system
prompt, the request as the only user message, tools from BFCL's own converter, tool_choice auto.
Every reply is checked against the tool schemas (the proposal's "teacher errors" filter).

Modes
  sync   --start S --n N        label ranks [S, S+N) with normal API calls (pilot, measures cost)
  submit --start S --n N        upload ranks [S, S+N) as one Batch API job (50% price)
  collect --batch-id ID         download a finished batch and append its labels
  auto   --start S [--n 10000]  label ranks [S, end) in 10k chunks, one batch at a time; resumable
                                 (state in data/teacher/batches.json)
Output: data/teacher/labels.jsonl (one line per rank; later lines for the same rank are ignored)
        data/teacher/cost_log.csv (tokens and $ per call group)
"""
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "teacher"
MODEL = "gpt-4o-mini-2024-07-18"
TEMPERATURE = 0.0
PRICE = {"sync": (0.15, 0.60), "batch": (0.075, 0.30)}  # $ per 1M input / output tokens (list price)
JS_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
            "array": list, "object": dict}


def request_body(row):
    return {"model": MODEL, "temperature": TEMPERATURE, "store": False,
            "messages": [{"role": "user", "content": row.query}],
            "tools": json.loads(row.oai_tools)}


def schema_check(calls, tools):
    """Return (ok, reason). calls: [{'name', 'arguments'(dict)}]; tools: OpenAI tools list."""
    spec = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    for c in calls:
        if c["name"] not in spec:
            return False, f"unknown tool {c['name']}"
        props = spec[c["name"]].get("properties", {})
        for r in spec[c["name"]].get("required", []):
            if r not in c["arguments"]:
                return False, f"missing required {r}"
        for k, v in c["arguments"].items():
            if k not in props:
                return False, f"invented argument {k}"
            t = props[k].get("type")
            if t in JS_TYPES and v is not None:
                if t == "integer" and isinstance(v, bool) or not isinstance(v, JS_TYPES[t]):
                    return False, f"type mismatch {k}: expected {t}"
    return True, ""


def parse_message(msg: dict, row):
    """msg: chat-completion message dict. Returns a label record."""
    name_map = json.loads(row.name_map)
    calls, err = [], ""
    for tc in msg.get("tool_calls") or []:
        try:
            args = json.loads(tc["function"]["arguments"])
        except json.JSONDecodeError:
            err = "arguments not valid JSON"
            break
        calls.append({"name": tc["function"]["name"], "arguments": args})
    ok, reason = (False, err) if err else schema_check(calls, json.loads(row.oai_tools))
    return {"rank": int(row.rank), "row_id": int(row.row_id), "category": row.category,
            "calls": [{"name": name_map.get(c["name"], c["name"]), "arguments": c["arguments"]} for c in calls],
            "content": msg.get("content") or "", "schema_ok": ok, "reason": reason}


def append(records, usage, mode, note):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "labels.jsonl", "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    pin, pout = PRICE[mode]
    cost = usage[0] / 1e6 * pin + usage[1] / 1e6 * pout
    new = not (OUT / "cost_log.csv").exists()
    with open(OUT / "cost_log.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "mode", "note", "n", "input_tokens", "output_tokens", "usd"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), mode, note, len(records), usage[0], usage[1], round(cost, 4)])
    return cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sync", "submit", "collect", "auto", "retry"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--batch-id")
    ap.add_argument("--below", type=int, help="retry: only ranks below this")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    client = OpenAI()
    pool = pd.read_parquet(ROOT / "data" / "pool.parquet")
    rows = {int(r.rank): r for r in pool.itertuples()} if a.mode == "collect" else None
    if a.mode == "auto":
        a.n = a.n if a.n != 20 else 10_000

    if a.mode == "sync":
        part = list(pool.iloc[a.start:a.start + a.n].itertuples())

        def one(row):
            r = client.chat.completions.create(**request_body(row))
            return parse_message(r.choices[0].message.model_dump(), row), (r.usage.prompt_tokens, r.usage.completion_tokens)

        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(one, part))
        recs = [x for x, _ in res]
        usage = (sum(u[0] for _, u in res), sum(u[1] for _, u in res))
        cost = append(recs, usage, "sync", f"ranks {a.start}-{a.start + a.n - 1}")
        print(f"labeled {len(recs)}; schema ok {sum(r['schema_ok'] for r in recs)}; "
              f"tokens in/out {usage}; ${cost:.4f} (${cost / len(recs) * 1000:.3f} per 1k at sync price)")

    elif a.mode == "retry":  # label every pool row that has no label yet (failed batch requests), normal API
        done = {json.loads(l)["rank"] for l in open(OUT / "labels.jsonl")}
        todo = [r for r in pool.itertuples() if int(r.rank) not in done and (a.below is None or r.rank < a.below)]
        print(f"{len(todo)} pool rows have no label; labeling them with the normal API", flush=True)
        client = OpenAI(max_retries=10)

        def one(row):
            try:
                r = client.chat.completions.create(**request_body(row))
            except Exception as e:  # keep going; the row stays unlabeled
                return None, (0, 0), f"{type(e).__name__}: {str(e)[:100]}"
            return (parse_message(r.choices[0].message.model_dump(), row),
                    (r.usage.prompt_tokens, r.usage.completion_tokens), None)

        for i in range(0, len(todo), 500):
            with ThreadPoolExecutor(6) as ex:
                res = list(ex.map(one, todo[i:i + 500]))
            recs = [x for x, _, _ in res if x]
            errs = [e for _, _, e in res if e]
            usage = (sum(u[0] for _, u, _ in res), sum(u[1] for _, u, _ in res))
            cost = append(recs, usage, "sync", f"retry {i}-{i + len(res) - 1}") if recs else 0.0
            print(time.strftime("%H:%M"), f"retry {i + len(res)}/{len(todo)}: labeled {len(recs)}, "
                  f"errors {len(errs)} {errs[:1]}; ${cost:.4f}", flush=True)

    elif a.mode == "submit":
        print("submitted batch", submit(client, pool, a.start, a.n))

    elif a.mode == "collect":
        collect(client, rows, a.batch_id)

    else:  # auto: label ranks [start, end of pool) in chunks of n, one batch at a time, resumable
        state_p = OUT / "batches.json"
        state = json.loads(state_p.read_text()) if state_p.exists() else {}
        rows = {int(r.rank): r for r in pool.itertuples()}
        chunks = [(s, min(a.n, len(pool) - s)) for s in range(a.start, len(pool), a.n)]
        for s, n in chunks:
            key = f"{s}-{s + n - 1}"
            if state.get(key, {}).get("collected"):
                continue
            if key not in state:
                state[key] = {"batch_id": submit(client, pool, s, n), "collected": False}
                state_p.write_text(json.dumps(state, indent=1))
            while not collect(client, rows, state[key]["batch_id"]):
                b = client.batches.retrieve(state[key]["batch_id"])
                if b.status in ("failed", "expired", "cancelled"):
                    raise SystemExit(f"batch {key} ended with status {b.status}: {b.errors}")
                time.sleep(120)
            state[key]["collected"] = True
            state_p.write_text(json.dumps(state, indent=1))
        print("auto labeling finished")


def submit(client, pool, start, n):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"batch_{start}_{start + n - 1}.jsonl"
    with open(path, "w") as f:
        for row in pool.iloc[start:start + n].itertuples():
            f.write(json.dumps({"custom_id": f"rank-{row.rank}", "method": "POST",
                                "url": "/v1/chat/completions", "body": request_body(row)}) + "\n")
    fobj = client.files.create(file=open(path, "rb"), purpose="batch")
    b = client.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions",
                              completion_window="24h", metadata={"ranks": f"{start}-{start + n - 1}"})
    print(time.strftime("%H:%M"), "submitted", b.id, f"ranks {start}-{start + n - 1}", flush=True)
    return b.id


def collect(client, rows, batch_id):
    """Append a finished batch's labels. Returns True when collected, False if not finished yet."""
    b = client.batches.retrieve(batch_id)
    print(time.strftime("%H:%M"), batch_id, b.status, b.request_counts, flush=True)
    if b.status != "completed":
        return False
    recs, tin, tout = [], 0, 0
    for line in client.files.content(b.output_file_id).text.splitlines():
        o = json.loads(line)
        rank = int(o["custom_id"].split("-")[1])
        body = o["response"]["body"]
        if o["response"]["status_code"] != 200:
            continue
        recs.append(parse_message(body["choices"][0]["message"], rows[rank]))
        tin += body["usage"]["prompt_tokens"]
        tout += body["usage"]["completion_tokens"]
    cost = append(recs, (tin, tout), "batch", f"batch {batch_id}")
    print(f"collected {len(recs)}; schema ok {sum(r['schema_ok'] for r in recs)}; ${cost:.4f}", flush=True)
    return True


if __name__ == "__main__":
    main()
