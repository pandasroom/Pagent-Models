#!/usr/bin/env python3
"""
Cloud Apple-Silicon Metal GPU LoRA Trainer (`mlx-lm`) for Pagent 12-Language 82-Subcategory NLU.
Runs 100% in GitHub Cloud (`macos-15` M1 Metal GPU runners) — zero load on the user's local Mac.
"""
import argparse
import collections
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request

DATASET_BASE = "https://github.com/pandasroom/Pagent-Models/releases/download/dataset-v1"

SHORT_SYSTEM_PROMPT = (
    'Pagent NLU JSON classifier. Output {"intents":[{"kind":"..."}]} '
    '(1 intent, or 2 if two separate actions are joined; {"intents":[{"kind":"unknown"}]} if canceled). '
    'Questions or recall requests even in Mode:record MUST use query*/searchMemory, NEVER write.'
)


def download_file(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 50_000:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Pagent-Cloud-Trainer/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    with open(dest, "wb") as f:
        f.write(data)
    print(f"[DL] {url} -> {dest} ({len(data)/1e6:.2f} MB)", flush=True)


def normalize_prompt_to_short(prompt_str: str, rng: random.Random) -> str:
    """Ensure 95% of NLU items use the compact 35-token production system prompt (4x faster Metal steps)."""
    if rng.random() < 0.05:
        return prompt_str
    marker = "<|im_end|>\n<|im_start|>user\n"
    idx = prompt_str.find(marker)
    if idx == -1:
        return prompt_str
    return f"<|im_start|>system\n{SHORT_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n" + prompt_str[idx + len(marker):]


def load_and_stratify(gz_path: str, strip_im_end: bool, seed: int = 20261207, boost_buckets: set | None = None):
    rng = random.Random(seed)
    buckets = collections.defaultdict(list)
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            prompt = r["prompt"]
            if r.get("task") == "nlu":
                prompt = normalize_prompt_to_short(prompt, rng)
            comp = r["completion"].strip()
            if strip_im_end and comp.endswith("<|im_end|>"):
                comp = comp[: -len("<|im_end|>")]
            elif not strip_im_end and not comp.endswith("<|im_end|>"):
                comp = comp + "<|im_end|>"
            sub = r.get("subcategory", "unk")
            buckets[(r.get("locale", "unk"), sub)].append(
                {
                    "prompt": prompt,
                    "completion": comp,
                    "task": r.get("task", "nlu"),
                    "locale": r.get("locale", "unk"),
                    "subcategory": sub,
                }
            )

    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    ordered = []
    ptrs = {k: 0 for k in keys}
    while True:
        added = 0
        rkeys = list(keys)
        rng.shuffle(rkeys)
        for k in rkeys:
            lst = buckets[k]
            repeats = 3 if (boost_buckets and k[1] in boost_buckets) else 1
            for _ in range(repeats):
                if ptrs[k] < len(lst):
                    ordered.append(lst[ptrs[k]])
                    ptrs[k] += 1
                    added += 1
        if added == 0:
            break
    return ordered, len(keys)


def detect_strip_im_end(model_id: str) -> bool:
    """Inspect exact token IDs produced by mlx_lm's CompletionsDataset so <|im_end|> appears exactly 3 times."""
    try:
        from mlx_lm.utils import load_tokenizer
        from mlx_lm.tuner.datasets import create_dataset
        import types

        tok = load_tokenizer(model_id)
        im_end_id = tok.encode("<|im_end|>", add_special_tokens=False)[0]
        sample_prompt = (
            f"<|im_start|>system\n{SHORT_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\nMode:record\nUtterance:test<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        cfg = types.SimpleNamespace(mask_prompt=True)

        for strip_flag, comp in [
            (True, '{"intents":[{"kind":"saveMemo"}]}'),
            (False, '{"intents":[{"kind":"saveMemo"}]}<|im_end|>'),
        ]:
            ds = create_dataset([{"prompt": sample_prompt, "completion": comp}], tok, cfg)
            item = ds.process(ds[0]) if hasattr(ds, "process") else ds[0]
            toks = list(item[0]) if isinstance(item, tuple) else list(item)
            cnt = toks.count(im_end_id)
            print(f"[EOS Check] strip_im_end={strip_flag} -> im_end_count={cnt}, tail_tokens={toks[-4:]}", flush=True)
            if cnt == 3:
                return strip_flag
    except Exception as e:
        print(f"[EOS Check Fallback] {e}", flush=True)
    return True


def build_yaml(
    model_id: str,
    data_dir: str,
    adapter_dir: str,
    iters: int,
    batch_size: int,
    rank: int,
    scale: float,
    lr: float,
    max_seq_len: int,
    grad_checkpoint: bool,
    use_cosine: bool,
    steps_per_report: int = 25,
    resume_adapter_file: str = "",
) -> str:
    warmup = max(25, int(iters * 0.04))
    decay_steps = max(25, iters - warmup)
    lines = [
        f'model: "{model_id}"',
        "train: true",
        "fine_tune_type: lora",
        f'data: "{data_dir}"',
        "seed: 20261207",
        "num_layers: 28",
        f"batch_size: {batch_size}",
        f"iters: {iters}",
        "val_batches: 12",
        f"learning_rate: {lr}",
        f"steps_per_report: {steps_per_report}",
        f"steps_per_eval: {max(250, iters // 6)}",
        f"save_every: {max(250, iters // 5)}",
        f'adapter_path: "{adapter_dir}"',
        f"max_seq_length: {max_seq_len}",
        f"grad_checkpoint: {'true' if grad_checkpoint else 'false'}",
        "mask_prompt: true",
        "lora_parameters:",
        f"  rank: {rank}",
        f"  scale: {scale}",
        "  dropout: 0.03",
    ]
    if resume_adapter_file:
        lines.append(f'resume_adapter_file: "{resume_adapter_file}"')
    if use_cosine:
        lines.extend([
            "lr_schedule:",
            "  name: cosine_decay",
            f"  warmup: {warmup}",
            "  warmup_init: 1.0e-6",
            f"  arguments: [{lr}, {decay_steps}, 1.5e-5]",
        ])
    return "\n".join(lines) + "\n"


def check_cosine_supported(lr: float) -> bool:
    try:
        from mlx_lm.tuner.utils import build_schedule
        sched = build_schedule({
            "name": "cosine_decay",
            "warmup": 50,
            "warmup_init": 1.0e-6,
            "arguments": [lr, 950, 1.5e-5],
        })
        _ = sched(10)
        return True
    except Exception as e:
        print(f"[Schedule] Falling back to constant LR ({e})", flush=True)
        return False


def run_calibration(yaml_path: str) -> tuple[bool, float]:
    """Streams mlx_lm stdout and measures exact wall time between iter 5 and iter 25."""
    t_at_5 = None
    t_at_25 = None
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "mlx_lm", "lora", "--config", yaml_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    t_proc_start = time.time()
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        # Match table row like "     5    2.048 ▼       26      0.7k"
        m = re.match(r"^\s*(\d+)\s+[0-9]+\.[0-9]+", line)
        if m:
            step = int(m.group(1))
            if step == 5 and t_at_5 is None:
                t_at_5 = time.time()
            elif step == 25 and t_at_25 is None:
                t_at_25 = time.time()
    rc = proc.wait()
    if rc != 0:
        return False, 0.0
    if t_at_5 and t_at_25 and (t_at_25 - t_at_5) > 0.5:
        return True, 20.0 / (t_at_25 - t_at_5)
    # Fallback estimate from total process time minus ~25s load overhead
    dt = max(10.0, time.time() - t_proc_start - 25.0)
    return True, 25.0 / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlx-model", required=True)
    ap.add_argument("--base-hf-model", required=True)
    ap.add_argument("--export-prefix", required=True)
    ap.add_argument("--target-minutes", type=float, default=70.0)
    ap.add_argument("--min-iters", type=int, default=1200)
    ap.add_argument("--max-iters", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--max-seq-len", type=int, default=224)
    ap.add_argument("--out-adapter-dir", required=True)
    ap.add_argument("--resume-adapter-file", default="")
    ap.add_argument("--offset-examples", type=int, default=0)
    ap.add_argument("--boost-buckets", default="")
    args = ap.parse_args()

    work_dir = "/tmp/pagent_mlx_work"
    data_dir = os.path.join(work_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    train_gz = os.path.join(work_dir, "train.jsonl.gz")
    val_gz = os.path.join(work_dir, "val.jsonl.gz")
    download_file(f"{DATASET_BASE}/pagent_nlu_train_12lang.jsonl.gz", train_gz)
    download_file(f"{DATASET_BASE}/pagent_nlu_val_12lang.jsonl.gz", val_gz)

    boost_set = {x.strip() for x in args.boost_buckets.split(",") if x.strip()} or None
    strip_im_end = detect_strip_im_end(args.mlx_model)
    train_rows_all, n_strata = load_and_stratify(train_gz, strip_im_end=strip_im_end, seed=20261207 + args.offset_examples, boost_buckets=boost_set)
    if args.offset_examples > 0 and args.offset_examples < len(train_rows_all) - 4000:
        train_rows = train_rows_all[args.offset_examples:]
    else:
        train_rows = train_rows_all
    val_rows, _ = load_and_stratify(val_gz, strip_im_end=strip_im_end, seed=99)

    with open(os.path.join(data_dir, "train.jsonl"), "w", encoding="utf-8") as wf:
        for r in train_rows:
            wf.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(data_dir, "valid.jsonl"), "w", encoding="utf-8") as wf:
        for r in val_rows[:984]:
            wf.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(data_dir, "test.jsonl"), "w", encoding="utf-8") as wf:
        for r in val_rows[984:1184]:
            wf.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")

    print(f"[Data] Ready: {len(train_rows):,} stratified train rows across {n_strata} (locale, subcategory) strata", flush=True)

    # 1. Calibrate steady-state Metal speed (try grad_checkpoint=False first for +35% speed; fallback to True)
    calib_dir = os.path.join(work_dir, "calib_adapters")
    calib_yaml = os.path.join(work_dir, "calib.yaml")
    use_grad_ckpt = False
    steady_it_sec = 0.4

    for ckpt_try in (False, True):
        shutil.rmtree(calib_dir, ignore_errors=True)
        with open(calib_yaml, "w") as f:
            f.write(build_yaml(
                model_id=args.mlx_model,
                data_dir=data_dir,
                adapter_dir=calib_dir,
                iters=25,
                batch_size=args.batch_size,
                rank=args.rank,
                scale=args.scale,
                lr=args.lr,
                max_seq_len=args.max_seq_len,
                grad_checkpoint=ckpt_try,
                use_cosine=False,
                steps_per_report=5,
            ))
        print(f"[Calib] Testing 25-step steady speed (grad_checkpoint={ckpt_try})...", flush=True)
        ok, rate = run_calibration(calib_yaml)
        shutil.rmtree(calib_dir, ignore_errors=True)
        if ok:
            use_grad_ckpt = ckpt_try
            steady_it_sec = rate
            break

    computed_iters = int(args.target_minutes * 60.0 * steady_it_sec)
    total_iters = max(args.min_iters, min(args.max_iters, computed_iters))
    est_min = total_iters / max(0.05, steady_it_sec) / 60.0
    print(
        f"[Calib] grad_checkpoint={use_grad_ckpt} | Steady speed = {steady_it_sec:.3f} it/s "
        f"({steady_it_sec * args.batch_size:.2f} ex/s) -> Running {total_iters:,} iters "
        f"({total_iters * args.batch_size:,} stratified examples, est {est_min:.1f} min)",
        flush=True,
    )

    # 2. Full LoRA Training
    os.makedirs(args.out_adapter_dir, exist_ok=True)
    use_cos = check_cosine_supported(args.lr)
    full_yaml = os.path.join(work_dir, "train_full.yaml")
    with open(full_yaml, "w") as f:
        f.write(build_yaml(
            model_id=args.mlx_model,
            data_dir=data_dir,
            adapter_dir=args.out_adapter_dir,
            iters=total_iters,
            batch_size=args.batch_size,
            rank=args.rank,
            scale=args.scale,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            grad_checkpoint=use_grad_ckpt,
            use_cosine=use_cos,
            steps_per_report=25,
            resume_adapter_file=args.resume_adapter_file,
        ))

    t0 = time.time()
    subprocess.check_call([sys.executable, "-u", "-m", "mlx_lm", "lora", "--config", full_yaml])
    elapsed_min = (time.time() - t0) / 60.0

    # 3. Quick 120-sample 12-language validation accuracy check
    val_acc = 0.0
    val_passed = 0
    val_tested = 0
    try:
        from mlx_lm import load, generate
        model, tokenizer = load(args.mlx_model, adapter_path=args.out_adapter_dir)
        nlu_val = [r for r in val_rows if r["task"] == "nlu"][:120]
        for s in nlu_val:
            out = generate(model, tokenizer, prompt=s["prompt"], max_tokens=96, verbose=False)
            raw_out = out.split("<|im_end|>")[0].strip()
            exp_raw = s["completion"].replace("<|im_end|>", "").strip()
            val_tested += 1
            try:
                g_obj = json.loads(raw_out[raw_out.find("{"): raw_out.rfind("}") + 1])
                e_obj = json.loads(exp_raw)
                gk = sorted([x.get("kind", "") for x in g_obj.get("intents", [])])
                ek = sorted([x.get("kind", "") for x in e_obj.get("intents", [])])
                if gk == ek:
                    val_passed += 1
            except Exception:
                pass
        val_acc = val_passed * 100.0 / max(1, val_tested)
        print(f"[Eval] {args.export_prefix} 12-Language Validation Exact Intent Match: {val_acc:.2f}% ({val_passed}/{val_tested})", flush=True)
    except Exception as e:
        print(f"[Eval Warning] {e}", flush=True)

    meta = {
        "export_prefix": args.export_prefix,
        "mlx_model": args.mlx_model,
        "base_hf_model": args.base_hf_model,
        "iters": total_iters,
        "batch_size": args.batch_size,
        "examples_seen": total_iters * args.batch_size,
        "strata_covered": n_strata,
        "rank": args.rank,
        "scale": args.scale,
        "lr": args.lr,
        "grad_checkpoint": use_grad_ckpt,
        "steady_it_per_sec": round(steady_it_sec, 4),
        "elapsed_minutes": round(elapsed_min, 2),
        "val_exact_intent_pct": round(val_acc, 2),
        "val_passed": val_passed,
        "val_tested": val_tested,
    }
    with open(os.path.join(args.out_adapter_dir, "train_meta.json"), "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)
    print("[DONE] Saved adapter & metadata to", args.out_adapter_dir, flush=True)


if __name__ == "__main__":
    main()
