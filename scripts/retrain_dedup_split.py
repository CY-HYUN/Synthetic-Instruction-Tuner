"""Re-train LoRA and prompt tuning on a split where no instruction sits in both training and validation, three seeds
each, and score every model (and the base model with no adapter) on that validation set under one loss definition.
Colab, free T4. Resumable: a finished run writes <out>/<run>.json and is skipped on the next start; a run cut off
mid-way resumes from its last epoch checkpoint in <out>/ckpt/<run>.

    # Colab, GPU runtime. Drive keeps results across disconnects.
    from google.colab import drive; drive.mount('/content/drive')
    !git clone -q --depth 1 https://github.com/CY-HYUN/Synthetic-Instruction-Tuner.git sit
    !pip -q install peft bitsandbytes
    # upload this file and eval_unseen_pairs.py (both in scripts/) to /content
    !BASE_MODEL=unsloth/Llama-3.2-3B python retrain_dedup_split.py sit --out /content/drive/MyDrive/sit_retrain --pilot
    !BASE_MODEL=unsloth/Llama-3.2-3B python retrain_dedup_split.py sit --out /content/drive/MyDrive/sit_retrain
    python retrain_dedup_split.py --selftest   # split checks only, no GPU

What changes against the recorded runs (notebooks 05, 05b), and why:
  split      the committed 1,000 rows are 534 distinct pairs, each repeated 1 to 3 times, and 82 of the 100 validation
             rows also sit in training. Here 100 instructions go to validation (one row each) and the other 434 keep
             all their rows in training, so the pipeline's repetition is kept and only the hold-out changes.
  loss       both methods train with the same code: no padding to 2048, padding masked in the labels (05 did this
             through SFTTrainer, 05b scored the padding). Scoring = eval_unseen_pairs 'real', token-weighted.
  schedule   warmup_ratio 0.03 for both (config.json; 05 used warmup_steps=100, longer than this run's ~100 steps).
             No best-checkpoint pick on validation: the final model is scored, so validation stays a test.
  batch      4 x 6 accumulation = 24, the recorded 12 x 2, because 12 sequences of 128k-vocab logits do not fit a T4.
  precision  FP16 on a T4 (recorded: BF16 on an A100); every number compared here is from this script on this GPU.
Kept from the recorded runs: base model, prompt template, LoRA r 8 / alpha 16 / dropout 0.05 / 7 modules, 20 random
virtual tokens, 3 epochs, learning rate 2e-4 (LoRA) and 3e-4 (prompt tuning), paged AdamW, cosine, weight decay 0.01.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

SPLIT_SEED, N_VAL_GROUPS = 42, 100
SEEDS = (0, 1, 2)
LR = {"lora": 2e-4, "prompt_tuning": 3e-4}


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def make_split(rows: list) -> tuple[list, list]:
    groups = {}
    for r in rows:
        groups.setdefault(norm(r["instruction"]), []).append(r)
    for k, g in groups.items():  # one answer per instruction, so one validation row stands for the whole group
        assert len({r["output"].strip() for r in g}) == 1, f"instruction with two answers: {k[:60]}"
    keys = sorted(groups)
    random.Random(SPLIT_SEED).shuffle(keys)
    val_keys = set(keys[:N_VAL_GROUPS])
    val = [groups[k][0] for k in sorted(val_keys)]
    train = [r for r in rows if norm(r["instruction"]) not in val_keys]
    check_split(train, val)
    return train, val


def check_split(train: list, val: list) -> None:
    seen = {norm(r["instruction"]) for r in train}
    leaked = [r["instruction"][:60] for r in val if norm(r["instruction"]) in seen]
    assert not leaked, f"{len(leaked)} validation instructions also in training: {leaked[:3]}"
    assert len({norm(r["instruction"]) for r in val}) == len(val), "a validation instruction appears twice"


def split_id(val: list) -> str:
    return hashlib.sha256("\n".join(sorted(norm(r["instruction"]) for r in val)).encode()).hexdigest()[:12]


def selftest() -> None:
    rows = [{"instruction": f"Q{i % 7}", "output": f"A{i % 7}"} for i in range(20)]
    global N_VAL_GROUPS
    keep, N_VAL_GROUPS = N_VAL_GROUPS, 2
    train, val = make_split(rows)
    held = sum(1 for r in rows for v in val if r["instruction"] == v["instruction"])
    assert len(val) == 2 and len(train) == 20 - held, (len(val), len(train), held)
    N_VAL_GROUPS = keep
    try:  # a planted leak, spelled differently, must be caught
        check_split([{"instruction": "what is 2+2?", "output": "4"}], [{"instruction": "What is 2 + 2", "output": "4"}])
        raise SystemExit("selftest FAILED: leak not caught")
    except AssertionError:
        pass
    try:
        make_split([{"instruction": "q", "output": "a"}, {"instruction": "q", "output": "b"}])
        raise SystemExit("selftest FAILED: two answers not caught")
    except AssertionError:
        pass
    print("selftest ok")


def load_model(base: str, method: str):
    import torch
    from peft import LoraConfig, PromptTuningConfig, PromptTuningInit, TaskType, get_peft_model, \
        prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    if method == "base":
        return model.eval()
    if method == "lora":  # as notebook 05
        model = prepare_model_for_kbit_training(model)
        cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    else:  # as notebook 05b
        cfg = PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=20,
                                 prompt_tuning_init=PromptTuningInit.RANDOM)
    model = get_peft_model(model, cfg)
    for p in model.parameters():  # FP16 mixed precision needs FP32 trainable weights
        if p.requires_grad:
            p.data = p.data.float()
    return model


def train_one(base, tok, method, seed, train_rows, ckpt_dir, max_steps):
    from datasets import Dataset
    from eval_unseen_pairs import text
    from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments, set_seed
    set_seed(seed)
    model = load_model(base, method)
    ds = Dataset.from_list([tok(text(r), truncation=True, max_length=2048) for r in train_rows])
    bs = int(os.environ.get("TRAIN_BATCH", "4"))
    total = max_steps if max_steps > 0 else math.ceil(len(train_rows) / 24) * 3
    # warmup_ratio 0.03 written as steps, the way HF rounds it: transformers 5.22 has neither warmup_ratio nor
    # group_by_length (Colab 2026-11-24), so batches are in shuffled order with dynamic padding
    args = TrainingArguments(
        output_dir=str(ckpt_dir), num_train_epochs=3, max_steps=max_steps, per_device_train_batch_size=bs,
        gradient_accumulation_steps=24 // bs, learning_rate=LR[method], weight_decay=0.01, optim="paged_adamw_32bit",
        lr_scheduler_type="cosine", warmup_steps=math.ceil(0.03 * total), fp16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=5,
        save_strategy="no" if max_steps > 0 else "epoch", save_total_limit=1, report_to="none", seed=seed,
        data_seed=seed)
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=DataCollatorForLanguageModeling(tok, mlm=False))  # masks padding in labels
    has_ckpt = ckpt_dir.exists() and any(p.name.startswith("checkpoint-") for p in ckpt_dir.iterdir())
    result = trainer.train(resume_from_checkpoint=True if has_ckpt and max_steps < 0 else None)
    return model.eval(), result, trainer.state.global_step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("--out", default="retrain_out")
    ap.add_argument("--pilot", action="store_true", help="5 LoRA steps, print the time a full run would take")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_unseen_pairs import score
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.2-3B")
    rows = json.loads((root / "data/filtered/sft_data.json").read_text(encoding="utf-8"))
    assert len(rows) == 1000, len(rows)
    train_rows, val = make_split(rows)
    sid = split_id(val)
    print(f"split {sid}: train {len(train_rows)} rows ({len({norm(r['instruction']) for r in train_rows})} "
          f"instructions), val {len(val)} rows, 0 shared instructions", flush=True)
    (out / "split.json").write_text(json.dumps({"split_id": sid, "seed": SPLIT_SEED, "train_rows": len(train_rows),
                                                "val_instructions": sorted(r["instruction"] for r in val)},
                                               indent=1), encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(str(root / "models/sft/final"))
    if tok.pad_token is None:
        tok.pad_token, tok.pad_token_id = tok.eos_token, tok.eos_token_id
    tok.padding_side = "right"
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "base_model": base,
           **{m: __import__(m).__version__ for m in ("transformers", "peft", "bitsandbytes")}}
    if a.pilot:
        t0 = time.time()
        _, res, steps = train_one(base, tok, "lora", 0, train_rows, out / "pilot", max_steps=5)
        per_step = res.metrics["train_runtime"] / steps
        full = math.ceil(len(train_rows) / 24) * 3
        print(f"pilot: {per_step:.1f} s/step, a full run is {full} steps = about {per_step * full / 60:.0f} min "
              f"(+ model load and scoring; pilot wall {time.time() - t0:.0f} s)", flush=True)
        return
    runs = [("base", None)] + [(m, s) for m in ("lora", "prompt_tuning") for s in SEEDS]
    for method, seed in runs:
        name = method if seed is None else f"{method}_seed{seed}"
        dest = out / f"{name}.json"
        if dest.exists():
            print(f"{name}: done earlier, skipped", flush=True)
            continue
        t0 = time.time()
        if method == "base":
            from transformers import set_seed
            set_seed(0)
            model, train_info = load_model(base, "base"), {}
        else:
            model, res, steps = train_one(base, tok, method, seed, train_rows, out / "ckpt" / name, max_steps=-1)
            train_info = {"train_loss": res.training_loss, "steps": steps, "log": res.metrics}
            model.save_pretrained(str(out / "adapters" / name))
        sc = score(model, tok, val, "real")
        loss = sum(sc["sums"]) / sum(sc["counts"])
        rec = {"run": name, "method": method, "seed": seed, "split_id": sid, "val_rows": len(val),
               "val_tokens": sum(sc["counts"]), "val_loss": loss, "val_perplexity": math.exp(loss),
               "seconds": round(time.time() - t0), **train_info, "env": env}
        dest.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"{name}: val loss {loss:.4f}, perplexity {math.exp(loss):.2f}, {rec['seconds']} s", flush=True)
        del model
        torch.cuda.empty_cache()
    summary = {"split_id": sid, "env": env, "methods": {}}
    for method in ("base", "lora", "prompt_tuning"):
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob(f"{method}*.json"))]
        assert all(r["split_id"] == sid for r in recs), "a result from another split is in the folder"
        losses = [r["val_loss"] for r in recs]
        summary["methods"][method] = {
            "runs": len(losses), "val_loss": losses, "mean": statistics.mean(losses),
            "sd": statistics.stdev(losses) if len(losses) > 1 else None,
            "perplexity_of_mean": math.exp(statistics.mean(losses))}
        m = summary["methods"][method]
        print(f"{method}: {m['runs']} runs, loss {m['mean']:.4f} (sd {m['sd']}), perplexity "
              f"{m['perplexity_of_mean']:.2f}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
