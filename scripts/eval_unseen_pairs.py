"""Re-score the committed SFT adapters on the validation set, split into pairs that also sit in training (82) and
pairs that do not (18), under both loss definitions the two training notebooks used. Colab, free T4, no training.

    # one Colab cell, GPU runtime, HF_TOKEN in Colab secrets (Llama 3.2 is gated):
    !git clone -q --depth 1 https://github.com/CY-HYUN/Synthetic-Instruction-Tuner.git sit
    !pip -q install peft bitsandbytes
    # the prompt-tuning weights are not in the public repo (.gitignore *.safetensors): upload the laptop's
    # models/prompt_tuning/final/adapter_model.safetensors (245,880 bytes) to sit/models/prompt_tuning/final/
    # (this script is not in the public repo either: upload it to sit/scripts/)
    !python sit/scripts/eval_unseen_pairs.py sit

Why two definitions (notebook cells quoted in docs, 2026-11-23):
  real   notebook 05 (LoRA): SFTTrainer's collator masks padding, so the loss averages over the text's own tokens.
  padded notebook 05b (prompt tuning): every example is padded to 2048 and labels = input_ids with the padding kept,
         collated by DefaultDataCollator, so the padding positions are scored too.
Calibration: 'real' for LoRA must land near the recorded eval_loss 0.5407, 'padded' for prompt tuning near 2.9795
(models/*/final/training_config.json). The recorded runs used BF16 on an A100; a T4 computes in FP16.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
# meta-llama/Llama-3.2-3B is gated (manual approval). unsloth/Llama-3.2-3B holds byte-identical weights: the LFS sha256
# of both model-0000x-of-00002.safetensors files match the meta-llama repo (Hub metadata, read 2026-11-23).
BASE = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.2-3B")
BATCH, MAX_LEN = 12, 2048  # both notebooks: eval batch 12 (config sft_batch_size / prompt_tuning_batch_size), max 2048
RECORDED = {"lora": 0.540707528591156, "prompt_tuning": 2.979475975036621}


def text(r: dict) -> str:  # the exact template of notebooks 05 (cell 23) and 05b (cell 22)
    return (f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{r['instruction']}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n{r['output']}<|eot_id|>")


def token_losses(model, enc: dict, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-example (sum of token losses, number of scored tokens), with the causal shift HF uses."""
    with torch.no_grad():
        logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.float()
    logits = logits[:, -labels.shape[1]:, :]  # prompt tuning prepends virtual tokens; score only the text positions
    shift_logits, shift_labels = logits[:, :-1, :], labels[:, 1:]
    loss = torch.nn.functional.cross_entropy(shift_logits.transpose(1, 2), shift_labels, ignore_index=-100,
                                             reduction="none")
    mask = shift_labels != -100
    return (loss * mask).sum(1).cpu(), mask.sum(1).cpu()


def score(model, tok, rows: list, definition: str) -> dict:
    # One example at a time: a batch of 12 needs 12 x length x 128k-vocab float logits (4.5 GB, out of memory on a T4).
    # With right padding an example's token losses do not depend on its batch mates, so the Trainer's figure (the
    # token-mean of each batch of 12, repeated per example) is rebuilt from the per-example sums below.
    sums, counts = [], []
    for r in rows:
        if definition == "real":
            enc = tok([text(r)], truncation=True, max_length=MAX_LEN, return_tensors="pt")
            labels = enc["input_ids"].clone()
            labels[labels == tok.pad_token_id] = -100  # what DataCollatorForLanguageModeling does
        else:
            enc = tok([text(r)], padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
            labels = enc["input_ids"].clone()  # padding kept in the labels, as in 05b
        enc = {k: v.to(model.device) for k, v in enc.items()}
        s, c = token_losses(model, enc, labels.to(model.device))
        sums.append(float(s[0]))
        counts.append(int(c[0]))
    trainer_style = []
    for i in range(0, len(rows), BATCH):
        batch_mean = sum(sums[i:i + BATCH]) / sum(counts[i:i + BATCH])
        trainer_style += [batch_mean] * len(sums[i:i + BATCH])
    return {"sums": sums, "counts": counts, "trainer_eval_loss": sum(trainer_style) / len(trainer_style)}


def subset(res: dict, keep: list) -> float:
    s = sum(x for x, k in zip(res["sums"], keep) if k)
    c = sum(x for x, k in zip(res["counts"], keep) if k)
    return s / c


def main() -> None:
    train = json.loads((ROOT / "data/filtered/sft_train.json").read_text(encoding="utf-8"))
    val = json.loads((ROOT / "data/filtered/sft_val.json").read_text(encoding="utf-8"))
    seen = {(r["instruction"], r["output"]) for r in train}
    overlap = [(r["instruction"], r["output"]) in seen for r in val]
    assert (len(val), sum(overlap)) == (100, 82), (len(val), sum(overlap))
    pt = ROOT / "models/prompt_tuning/final/adapter_model.safetensors"
    assert pt.exists() and pt.stat().st_size == 245880, f"upload the prompt-tuning weights to {pt}"
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/sft/final"))  # the tokenizer saved with the training run
    if tok.pad_token is None:  # both notebooks
        tok.pad_token, tok.pad_token_id = tok.eos_token, tok.eos_token_id
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    out = {"base_model": BASE, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "transformers": __import__("transformers").__version__, "peft": __import__("peft").__version__,
           "bitsandbytes": __import__("bitsandbytes").__version__, "recorded": RECORDED, "results": {}}
    for name, path in (("lora", "models/sft/final"), ("prompt_tuning", "models/prompt_tuning/final")):
        base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto")
        model = PeftModel.from_pretrained(base, str(ROOT / path)).eval()
        for definition in ("real", "padded"):
            t0 = time.time()
            res = score(model, tok, val, definition)
            out["results"][f"{name}/{definition}"] = {
                "trainer_eval_loss": res["trainer_eval_loss"], "all_100": subset(res, [True] * 100),
                "overlap_82": subset(res, overlap), "unseen_18": subset(res, [not o for o in overlap]),
                "seconds": round(time.time() - t0, 1)}
            print(name, definition, json.dumps(out["results"][f"{name}/{definition}"]), flush=True)
        del model, base
        torch.cuda.empty_cache()
    r = out["results"]
    for name, definition in (("lora", "real"), ("prompt_tuning", "padded")):
        got = r[f"{name}/{definition}"]["trainer_eval_loss"]
        print(f"calibration {name} ({definition}): {got:.4f} vs recorded {RECORDED[name]:.4f}, "
              f"{100 * (got / RECORDED[name] - 1):+.1f}%")
    Path("eval_unseen_pairs.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote eval_unseen_pairs.json")


if __name__ == "__main__":
    main()
