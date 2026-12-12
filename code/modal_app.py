"""Train (LoRA) and evaluate (official BFCL) the Qwen2.5-1.5B student on Modal.

  modal run code/modal_app.py::train_run --name s500_seed0 --size 500 --seed 0
  modal run code/modal_app.py::eval_run  --name s500_seed0            # trained student
  modal run code/modal_app.py::eval_run  --name base                  # untrained student
  modal run code/modal_app.py::eval_run  --name fewshot3              # 3-shot baseline
Every call appends wall time and estimated cost to results/modal_log.csv (checklist item 8).
"""
import csv
import json
import time
from pathlib import Path

import modal

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
GPU, GPU_USD_PER_H = "A100-40GB", 2.10  # check Modal's pricing page; used only for the estimate
CATS = "simple_python,multiple,parallel,parallel_multiple,irrelevance"
CFG = dict(lora_r=16, lora_alpha=32, lora_dropout=0.05, lr=2e-4, epochs=2, batch=4, grad_accum=4, grad_ckpt=True,
           max_len=2048, warmup_ratio=0.03, scheduler="cosine",
           targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
ROOT = Path(__file__).resolve().parents[1]

app = modal.App("fc-distill")
vol = modal.Volume.from_name("fc-distill", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("bfcl-eval[oss-eval-vllm]==2026.3.23", "transformers==4.51.3", "peft==0.15.2",
                 "accelerate==1.6.0", "pandas", "pyarrow==19.0.1",
                 "soundfile")  # imported by qwen_agent, which BFCL's model registry loads
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(ROOT / "code", "/root/code")
)


@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=10 * 3600)
def train(name: str, data_file: str, seed: int, cfg: dict):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                              TrainingArguments)

    t0 = time.time()
    vol.reload()  # pick up freshly uploaded training files
    rows = [json.loads(l) for l in open(f"/vol/data/{data_file}")]
    tok = AutoTokenizer.from_pretrained(BASE)
    feats, trunc = [], 0
    for r in rows:
        p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(r["completion"], add_special_tokens=False)["input_ids"]
        ids, lab = (p + c)[: cfg["max_len"]], ([-100] * len(p) + c)[: cfg["max_len"]]
        trunc += len(p) + len(c) > cfg["max_len"]
        feats.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": lab})
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                                             lora_dropout=cfg["lora_dropout"], target_modules=cfg["targets"],
                                             task_type="CAUSAL_LM"))
    out = f"/vol/runs/{name}"
    args = TrainingArguments(output_dir=f"{out}/ckpt", per_device_train_batch_size=cfg["batch"],
                             gradient_accumulation_steps=cfg["grad_accum"], num_train_epochs=cfg["epochs"],
                             learning_rate=cfg["lr"], lr_scheduler_type=cfg["scheduler"],
                             warmup_ratio=cfg["warmup_ratio"], bf16=True, logging_steps=10,
                             save_strategy="no", seed=seed, data_seed=seed, report_to=[],
                             group_by_length=True, dataloader_num_workers=2, remove_unused_columns=False,
                             gradient_checkpointing=cfg["grad_ckpt"],
                             gradient_checkpointing_kwargs={"use_reentrant": False})
    tr = Trainer(model=model, args=args, train_dataset=feats,
                 data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    res = tr.train()
    model.save_pretrained(f"{out}/adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(f"{out}/merged", safe_serialization=True)
    tok.save_pretrained(f"{out}/merged")
    info = {"name": name, "data_file": data_file, "seed": seed, "cfg": cfg, "n": len(feats), "truncated": int(trunc),
            "train_loss": res.training_loss, "log": tr.state.log_history, "seconds": time.time() - t0}
    Path(f"{out}/train_info.json").write_text(json.dumps(info, indent=1))
    vol.commit()
    return {k: info[k] for k in ("name", "n", "truncated", "train_loss", "seconds")}


@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=4 * 3600)
def evaluate(name: str):
    import glob
    import os
    import sys

    t0 = time.time()
    vol.reload()  # see models committed by other containers (a stale view scored the wrong model once)
    os.environ["BFCL_PROJECT_ROOT"] = f"/vol/bfcl/{name}"
    os.makedirs(os.environ["BFCL_PROJECT_ROOT"], exist_ok=True)
    sys.path.insert(0, "/root/code")
    import bfcl_register  # noqa: F401  registers the student configs
    from bfcl_eval.__main__ import cli

    key = bfcl_register.FEWSHOT if name == "fewshot3" else bfcl_register.STUDENT
    gen = ["generate", "--model", key, "--test-category", CATS, "--backend", "vllm", "--num-gpus", "1",
           "--allow-overwrite"]
    if name not in ("base", "fewshot3"):
        gen += ["--local-model-path", f"/vol/runs/{name}/merged"]
    cli(gen, standalone_mode=False)
    cli(["evaluate", "--model", key, "--test-category", CATS], standalone_mode=False)
    scores = _read_scores(os.environ["BFCL_PROJECT_ROOT"])
    vol.commit()
    return {"name": name, "scores": scores, "seconds": time.time() - t0}


@app.function(image=image, volumes={"/vol": vol}, timeout=20 * 3600)
def pipeline(name: str, data_file: str, seed: int, cfg: dict):
    """Train then score in the cloud, with no local client needed (for detached long runs)."""
    tr = train.remote(name, data_file, seed, cfg)
    ev = evaluate.remote(name)
    out = {"train": tr, "eval": ev}
    vol.reload()  # this container's view predates the train/eval containers' writes
    Path(f"/vol/runs/{name}").mkdir(parents=True, exist_ok=True)
    Path(f"/vol/runs/{name}/pipeline_result.json").write_text(json.dumps(out))
    vol.commit()
    return out


def _read_scores(project_root: str):
    """Parse BFCL score files: header line = accuracy; following lines = one failed entry each."""
    import glob
    scores = {}
    for f in glob.glob(f"{project_root}/score/**/*_score.json", recursive=True):
        with open(f) as fh:
            head = json.loads(fh.readline())
            fails = [json.loads(l) for l in fh if l.strip()]
        cat = Path(f).name.replace("BFCL_v4_", "").replace("_score.json", "")
        scores[cat] = {"accuracy": head.get("accuracy"), "correct": head.get("correct_count"),
                       "total": head.get("total_count"),
                       "error_types": [e.get("error_type", "") for e in fails],
                       "failed_ids": [e.get("id") for e in fails]}
    return scores


@app.function(image=image, volumes={"/vol": vol}, timeout=600)
def fetch_scores(name: str):
    """Re-read a finished run's BFCL scores from the volume (no GPU)."""
    return {"name": name, "scores": _read_scores(f"/vol/bfcl/{name}"), "seconds": 0}


def _log(kind, name, seconds, extra=""):
    p = ROOT / "results" / "modal_log.csv"
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "kind", "name", "gpu", "seconds", "est_usd", "extra"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), kind, name, GPU, round(seconds),
                    round(seconds / 3600 * GPU_USD_PER_H, 3), extra])


@app.local_entrypoint()
def train_run(name: str, size: int, seed: int = 0, mix: str = "natural"):
    data_file = f"train_{size}.jsonl" if mix == "natural" else f"train_{mix}_{size}.jsonl"
    with vol.batch_upload(force=True) as up:
        up.put_file(str(ROOT / "data" / "train" / data_file), f"/data/{data_file}")
    r = train.remote(name, data_file, seed, CFG)
    _log("train", name, r["seconds"], f"n={r['n']} loss={r['train_loss']:.4f} truncated={r['truncated']}")
    print(r)


@app.local_entrypoint()
def eval_run(name: str):
    r = evaluate.remote(name)
    (ROOT / "results" / "bfcl").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "bfcl" / f"{name}.json").write_text(json.dumps(r, indent=1))
    _log("eval", name, r["seconds"])
    print({c: v["accuracy"] for c, v in r["scores"].items()})


@app.local_entrypoint()
def fetch_run(name: str):
    r = fetch_scores.remote(name)
    (ROOT / "results" / "bfcl" / f"{name}.json").write_text(json.dumps(r, indent=1))
    print({c: v["accuracy"] for c, v in r["scores"].items()})
