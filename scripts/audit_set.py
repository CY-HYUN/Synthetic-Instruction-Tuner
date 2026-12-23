"""Count what no per-sample filter can see in the committed data: copies, prompts that open with a worked solution, answers
in one format, and prompts shared by training and validation. CPU only, standard library.

    python scripts/audit_set.py              # prints the counts, writes evaluation/results/set_audit.json
    python scripts/audit_set.py --selftest   # a planted copy, solution prompt and leak are counted, clean rows are not
"""
import argparse
import json
import re
import sys
from pathlib import Path

from retrain_dedup_split import norm

ROOT = Path(__file__).resolve().parent.parent
OPENS = re.compile(r"[#*\s]*step\s*1\b", re.I)  # a prompt that starts by solving
HAS = re.compile(r"\bstep\s*1\b", re.I)  # an answer written in that format


def prompt(row: dict) -> str:
    return row["instruction"] if "instruction" in row else row["prompt"]


def audit(rows: list) -> dict:
    distinct = {norm(prompt(r)): prompt(r) for r in rows}
    solved = sum(bool(OPENS.match(p)) for p in distinct.values())
    return {"rows": len(rows), "distinct_prompts": len(distinct), "open_with_step_1": solved,
            "share": round(solved / len(distinct), 3)}


def shared(train: list, val: list) -> int:
    seen = {norm(prompt(r)) for r in train}
    return sum(norm(prompt(r)) in seen for r in val)


def in_format(texts: list) -> int:
    return sum(bool(HAS.search(t)) for t in texts)


def selftest() -> None:
    rows = [{"instruction": t} for t in ("## Step 1: Add\n2 + 2 = 4", "What is 2 + 2?", "what is 2 + 2", "List step 10 of 12.")]
    assert audit(rows) == {"rows": 4, "distinct_prompts": 3, "open_with_step_1": 1, "share": 0.333}
    assert shared(rows[:2], rows[2:]) == 1 and shared(rows[:1], rows[1:]) == 0
    assert in_format(["## Step 1: Add", "First, Step 1 is to add.", "Step 10 of 12", "4"]) == 2
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        return selftest()

    def load(rel: str) -> list:
        return json.loads((ROOT / rel).read_text(encoding="utf-8"))

    train = load("data/filtered/sft_train.json")
    probes = load("evaluation/results/instruction_following_results.json") + load("evaluation/results/knowledge_test_results.json")
    out = {
        "generated": audit(load("data/raw/instructions_raw.json")),
        "kept": audit(load("data/filtered/instructions_filtered.json")),
        "sft_val_prompts_also_in_train": shared(train, load("data/filtered/sft_val.json")),
        "dpo_val_prompts_also_in_train": shared(load("data/preference/dpo_train.json"), load("data/preference/dpo_val.json")),
        "sft_train_rows": len(train),
        "sft_train_answers_in_step_1_format": in_format([r["output"] for r in train]),
        "probe_answers_in_step_1_format": {m: in_format([p[m] for p in probes]) for m in ("base", "sft", "dpo")},
        "probes": len(probes),
    }
    (ROOT / "evaluation/results/set_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    json.dump(out, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
