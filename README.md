# Synthetic Instruction Tuner

A complete low-cost LLM fine-tuning pipeline built on Google Colab: generate 1,500 synthetic instruction-response pairs with Magpie prompting, quality-filter them (1,258 pass) and keep the top 1,000, build 600 reward-model-scored preference pairs, then train and compare **LoRA**, **Prompt Tuning**, and **DPO** on Llama-3.2-3B — with all datasets, trained adapters, and measurements committed in this repo.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab)](https://colab.research.google.com/)
[![Model](https://img.shields.io/badge/Model-Llama--3.2--3B-orange.svg)](https://huggingface.co/meta-llama/Llama-3.2-3B)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Trained adapters on Hugging Face:** [LoRA SFT](https://huggingface.co/CY-HYUN/Llama-3.2-3B-SynthInstruct-LoRA-SFT) · [LoRA + DPO](https://huggingface.co/CY-HYUN/Llama-3.2-3B-SynthInstruct-LoRA-DPO). Each loads on top of the gated meta-llama/Llama-3.2-3B base; the model card has the code.

---

## Results (every number traces to a committed artifact)

| Method | Trainable params* | Val loss | Peak GPU mem | Train time (A100) | Inference |
|---|---|---|---|---|---|
| **LoRA SFT** (r=8) | 12,156,928 (0.67%) | **0.54** | 5.3 GB | 8.2 min | 7.7 tok/s |
| **Prompt Tuning** (20 virtual tokens) | 61,440 (0.003%) | 2.98 | 5.9 GB | 18.8 min | 8.4 tok/s |
| **DPO** (on top of SFT) | 12,156,928 (0.67%) | 0.55 (DPO loss) | **4.7 GB** | **2.2 min** | **8.7 tok/s** |

\*Percentages as PEFT counted them on the 4-bit-loaded model; LoRA is about 0.38% of the full 3.2B Llama-3.2-3B. Sources: `evaluation/metrics/{lora,prompt_tuning,dpo}_metrics.json` (memory, time, throughput) and `models/{sft,dpo,prompt_tuning}/final/training_config.json` (losses). Step counts cross-check the data: 900 SFT samples x 3 epochs / effective batch 24 = 114 recorded steps; 540 DPO pairs / effective batch 16 = 34 recorded steps.

What the table does not have: the validation loss of the base model with no adapter was not measured, so the losses compare the methods with each other, not with the untuned model. Each method was trained once (one seed). The retrain below fills both gaps.

**What the numbers say:**

- **Re-trained on a de-duplicated split, three seeds each, LoRA cut validation perplexity from 3.02 (base model, no adapter) to 1.98.** Prompt Tuning ended worse than the base (3.62) in all three runs. The 0.54 vs 2.98 in the table above is the original single run. 82 of its 100 validation pairs were also in training, and the two notebooks scored loss differently (Prompt Tuning counted padding), so it is not a like-for-like comparison. Details in the next section.
- **Single-epoch DPO trained in ~2 minutes at 4.7 GB peak memory** (540 training pairs, beta=0.1). Held-out DPO loss reached 0.55, down from the 0.693 (ln 2) it starts at when the policy equals the reference. This is a preference loss, not comparable to SFT's 0.54 cross-entropy.
- **Data pipeline is fully materialized in-repo**: 1,500 generated pairs → 1,258 passed the 6-filter QC (83.9% pass rate, mean quality score 0.91 among them) → top 1,000 kept → 600 preference pairs whose reward margins (mean 1.78, min 0.53) all clear the 0.5 selection gate.
- **Fine-tuning changed response behavior** (measured over the 10 qualitative probes in `evaluation/results/evaluation_summary.json`): DPO responses are +21% longer (139.6 vs 115.8 words), use +67% more unique words, and pack content into 36% fewer sentences (counted as `.`, `!`, `?` marks) than the base model.

![Efficiency comparison](./evaluation/figures/efficiency_comparison.png)

*Parameter, memory, speed, and loss comparison across methods, generated from the committed metrics files.*

### Re-trained on a de-duplicated split (November 2026)

The 1,000 kept pairs hold only 534 distinct instructions, and the original 900/100 split put 82 of the 100 validation pairs in training as well. The two training notebooks also scored loss differently: notebook 05 (LoRA) counted the text's own tokens, notebook 05b (Prompt Tuning) padded every example to 2,048 tokens and counted the padding too (`evaluation/results/unseen_pairs_2026-11-23.json`).

`scripts/retrain_dedup_split.py` fixes both. 100 instructions go to validation (one row each, split seed 42) and every training row with one of them is dropped, leaving 815 training rows and no shared instruction. Both methods train three times (seeds 0, 1, 2) with the original learning rates, the model after the last epoch is scored with no checkpoint picked on validation, and the base model with no adapter is scored on the same 100 rows. One loss definition for all: the text's own tokens, token-weighted.

| Model | Training runs | Val loss, mean (sd) | Perplexity |
|---|---|---|---|
| Base model, no adapter | none | 1.105 | 3.02 |
| **LoRA** (r=8) | 3 | **0.682** (0.002) | **1.98** |
| Prompt Tuning (20 tokens) | 3 | 1.288 (0.024) | 3.62 |

Free Colab T4, 4-bit NF4 base with FP16 compute (the original runs used an A100 with BF16). Source: `evaluation/results/retrain_dedup_split_2026-11-27.json`; the per-run files, the log and the trained prompts are in [the folder of the same name](evaluation/results/retrain_dedup_split_2026-11-27/).

- LoRA's three runs nearly coincide, so the gain over the base model is not seed luck.
- Prompt Tuning was worse than the untuned base in every run. In the seed-2 run, its training loss (mean 1.255 over the last two epochs) also stayed above the base model's validation loss (1.105), so this is not overfitting. In this setup (20 random-init virtual tokens, learning rate 3e-4, 3 epochs) it never reached the base model's level. Other inits and learning rates were not tried.
- The loss ratio between the two methods is 1.9x, not the 5.5x the original run suggested.

### What the set itself holds (December 2026)

The filters look at one pair at a time. `scripts/audit_set.py` counts over the whole set, and two problems show up that no filter reports (`evaluation/results/set_audit.json`):

| Count | Generated (1,500) | Kept (1,000) |
|---|---|---|
| Distinct prompts | 800 | 534 |
| Distinct prompts that open with "Step 1" | 567 (70.9%) | 378 (70.8%) |

- **The copies come from resuming, not from the model.** Notebook 02 sets the seed to 42 each time it starts and then continues from the checkpoint, so a new Colab session generated the same pairs again.
- **Most prompts are worked solutions, not questions.** With an empty user turn the generator often opens with a Markdown heading and solves a problem nobody asked. The Magpie authors' script for Llama 3.1 blocks `#` as the first token; notebook 02 does not.
- **The filters score such rows high.** Row 103 of `data/raw/instructions_raw.json` is a full solution with a wrong final answer (1243; the divisors of 1001 sum to 1344). The reply confirms it, the score is 0.91, and the row is in the training file three times.
- **One answer format takes over.** "Step 1" is in 404 of the 900 SFT training answers. On the 10 probes it appears in 9 SFT answers and 7 DPO answers, and in 0 of the base model's.

Not fixed yet: the data files, and the adapters trained on them, are unchanged.

### Not measured: standard benchmarks

No notebook in this repo runs MMLU, HellaSwag, ARC or TruthfulQA. Notebook 09 falls back to hardcoded "sample benchmark data for demonstration" when no benchmark file exists, and those placeholder values sit in `evaluation/metrics/full_comparison_report.json` (the `benchmark_results` block and its "57.5% avg" finding), the `Avg Benchmark` column of `evaluation/metrics/comparison_summary.csv`, and `evaluation/figures/benchmark_comparison.png` / `tradeoff_analysis.png`. They are not results. Running `lm-eval-harness` (already in `requirements.txt`) against the committed adapters is the next step.

---

## Quick Start

Clone the repository:

```bash
git clone https://github.com/CY-HYUN/Synthetic-Instruction-Tuner.git
cd Synthetic-Instruction-Tuner
```

### Inspect the results — no GPU needed

Datasets, adapters, and all measurements are committed (~167 MB), so you can verify every claim locally with the Python standard library:

```bash
python -m json.tool evaluation/metrics/dpo_metrics.json
python -m json.tool models/dpo/final/training_config.json
python -c "import json; d=json.load(open('data/preference/preference_data.json', encoding='utf-8')); print(len(d), 'preference pairs; first margin =', round(d[0]['margin'], 3))"
```

### Use the trained adapters (GPU + gated-model access required)

The final LoRA adapters are committed at `models/sft/final/` and `models/dpo/final/` (~47 MB each). Loading them requires a CUDA GPU, `pip install -r requirements.txt`, and a Hugging Face token with access to the gated [meta-llama/Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# Same 4-bit settings as notebooks/06_dpo_training.ipynb
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B", quantization_config=bnb_config, device_map="auto"
)
model = PeftModel.from_pretrained(base, "models/dpo/final")   # or "models/sft/final"
tokenizer = AutoTokenizer.from_pretrained("models/dpo/final")
```

Note: the prompt-tuning adapter weights are **not** committed (only its config/tokenizer files are); rerun `notebooks/05b_prompt_tuning.ipynb` to recreate them.

### Reproduce the full pipeline (Colab)

The notebooks are Colab-native: they mount Google Drive and read paths from `config.json` (`/content/drive/MyDrive/synthetic-instruction-tuner/...`). To reproduce:

1. Copy this folder to Google Drive as `MyDrive/synthetic-instruction-tuner/`.
2. Add `HF_TOKEN` to Colab secrets (needs Llama gated-model access).
3. Run the notebooks in order — each stage consumes the previous stage's outputs:

| # | Notebook | What it does | Output |
|---|----------|--------------|--------|
| 01 | `01_setup.ipynb` | Environment, dependencies, config | — |
| 02 | `02_magpie_generation.ipynb` | Magpie generation with Llama-3.1-8B-Instruct (4-bit) | `data/raw/instructions_raw.json` (1,500) |
| 03 | `03_quality_filtering.ipynb` | 6-filter QC, keep top 1,000 | `data/filtered/` |
| 04 | `04_preference_generation_STABLE_OPTIMIZED.ipynb` | Multi-temperature sampling + reward-model scoring | `data/preference/` (600 pairs) |
| 05 | `05_sft_training.ipynb` | LoRA SFT, 3 epochs | `models/sft/final/` |
| 05b | `05b_prompt_tuning.ipynb` | Prompt Tuning comparison arm | `models/prompt_tuning/final/` |
| 06 | `06_dpo_training.ipynb` | DPO alignment, 1 epoch | `models/dpo/final/` |
| 07 | `07_benchmark_evaluation.ipynb` | Qualitative probes: instruction following, knowledge, response metrics | `evaluation/results/` |
| 08 | `08_agent_evaluation.ipynb` | Agent-capability probes (planning, multi-turn, feedback) | `evaluation/results/` |
| 09 | `09_comparative_analysis.ipynb` | Aggregate metrics, figures, comparison report | `evaluation/metrics/`, `evaluation/figures/` |

Approximate cost of the original run: about 200 Colab compute units (my estimate; not logged in the repo). Magpie generation ran on a free-tier T4; preference generation and all training ran on A100s (Pro tier), as the GPU names printed in notebooks 02, 04, 05, 05b and 06 show. The rule-based filtering in notebook 03 needs no GPU. Long generation jobs checkpoint every 100 samples to survive Colab disconnects. Running fully local instead of Colab requires editing the Drive paths in `config.json` and the `google.colab` imports.

---

## Pipeline Architecture

```
Magpie generation ──► Quality filtering ──► Preference pairs ──► SFT ──► DPO ──► Evaluation
Llama-3.1-8B-Instruct   6 rule-based filters   4 temperatures        LoRA r=8   beta=0.1   qualitative probes
(4-bit, template-only)  weighted score >= 0.5  (0.6/0.8/1.0/1.2)     alpha=16   1 epoch    + efficiency metrics
1,500 pairs             1,258 pass (83.9%)     reward margin >= 0.5  3 epochs   lr 5e-5    + figures
                        top 1,000 kept         600 pairs             lr 2e-4
                                                     │
                                                     └──► Prompt Tuning (20 tokens) as the comparison arm
```

- **Magpie generation**: the chat template is sent with an empty user turn; the instruct model generates *both* the instruction and the response. No seed data, no API costs.
- **Quality filtering** (run inline in notebook 03; `src/filtering/quality_filter.py` has the same six checks and weights but fails a phrase repeated more than 3 times where the notebook allows 8, and passes 659 of the 1,500): six rule-based checks — length, language, repetition, format, toxicity, content quality — combined as a weighted score (weights 0.15/0.10/0.20/0.15/0.15/0.25, threshold 0.5). Failure breakdown from `evaluation/results/filtering_stats.json`: repeated phrases 156, too short 76, harmful content 5, refusals 5.
- **Preference generation** (notebook 04; `src/preference/preference_generator.py` is a module version that takes the number of responses from `config.json`): sample 4 responses per instruction at temperatures 0.6–1.2, score each with `OpenAssistant/reward-model-deberta-v3-large-v2`, keep best-vs-worst pairs only when the reward margin is ≥ 0.5.
- **Training**: LoRA (r=8, alpha=16, dropout 0.05, all 7 linear projections) and Prompt Tuning (20 virtual tokens) on the same 900/100 split; DPO (beta=0.1, lr 5e-5, single epoch) on the 540/60 preference split, with the frozen SFT model as reference.

### Repository layout

```
Synthetic-Instruction-Tuner/
├── notebooks/          # 01-09 pipeline notebooks (+ archive/ of earlier 04 variants)
├── src/                # QualityFilter and PreferenceGenerator modules
├── data/               # committed datasets: raw (1,500), filtered (1,000), preference (600)
├── models/             # sft/final + dpo/final adapters (committed); prompt_tuning/final configs
├── evaluation/         # figures/ (7 PNG), metrics/ (JSON+CSV), results/ (JSON)
├── docs/               # DETAILS.md (methodology deep-dive) + plan/requirements/tech-stack docs
├── config.json         # central config: models, hyperparameters, Colab Drive paths
└── requirements.txt
```

---

## Key Findings

1. **In this setup LoRA helped and prompt tuning did not.** On the de-duplicated split LoRA reached perplexity 1.98 against 3.02 for the untuned base, with a run-to-run loss sd of 0.002. Prompt tuning ended worse than the base in all three seeds (3.62). Its 20 vectors started from random values and trained for 102 steps at a learning rate of 3e-4, so this is a result about that recipe. It does not show that 61K parameters are too few.
2. **DPO is cheap once you have SFT.** One epoch over 540 preference pairs took 34 optimizer steps (~2 min) and the lowest peak memory of all three methods (4.7 GB with 4-bit dual-model loading). Its 0.55 is DPO loss on 60 held-out pairs, a different quantity from SFT's 0.54 cross-entropy.
3. **The margin gate was enforced.** Requiring reward margin ≥ 0.5 yielded pairs with mean margin 1.78, and the committed `preference_data.json` shows a minimum margin of 0.53. Rejected candidates were not kept, so how much the gate changed the data is not measured.
4. **Rule-based filters caught broken text, not a broken set.** 83.9% of Magpie outputs passed six interpretable filters; the most common failure was phrase repetition (156 of 242 failures), not toxicity (5). They do not count copies, and none of them can reject a prompt that is not a question (see "What the set itself holds"). Whether training on unfiltered data would have scored worse was not tested.
5. **Fine-tuning changed style measurably even with 1,000 samples**: longer, denser, lexically richer responses on the 10 qualitative probes (+21% length, +67% unique words, −36% sentence count for DPO vs base). "Step 1", the opening of most training prompts, appears in 9 of 10 SFT answers and in none of the base model's.

![SFT training curves](./evaluation/figures/sft_training_curves.png)

More depth — filter design, Magpie template mechanics, hyperparameter rationale, troubleshooting log, and a claim-by-claim data-provenance table — in **[docs/DETAILS.md](docs/DETAILS.md)**.

---

## Tech Stack

- **Models**: Llama-3.1-8B-Instruct (data generator, 4-bit NF4), Llama-3.2-3B (fine-tuning base), OpenAssistant reward-model-deberta-v3-large-v2 (preference scoring)
- **Training**: PyTorch, Hugging Face Transformers, PEFT (LoRA, Prompt Tuning), TRL (DPO), bitsandbytes (4-bit quantization)
- **Evaluation & analysis**: pandas, numpy, matplotlib, seaborn
- **Infrastructure**: Google Colab (free T4 + A100 Pro tier), checkpoint-based recovery for 12-hour session limits

## Limitations

- **The first runs have no base-model loss and one seed each.** The November 2026 retrain adds both for LoRA and Prompt Tuning, not for DPO.
- **The training data is not cleaned yet**: copies and solution-style prompts are still in it (see "What the set itself holds").
- **The DPO hold-out is not clean**: 43 of its 60 prompts are also in DPO training.
- **No measured standard-benchmark scores yet** — see "Not measured: standard benchmarks" above. `lm-eval` is installed by the notebooks but was never run; the qualitative evaluation covers only 10 probes.
- **Colab-native notebooks**: paths in `config.json` point at Google Drive; local execution needs edits.
- **Prompt-tuning adapter weights not committed** (excluded by `.gitignore`); only SFT and DPO adapters ship with the repo.
- **Known config drift**: `config.json` lists a `response_models` trio and a 0.8/0.2 split that the actually-used notebook 04 and the committed splits (900/100, 540/60) do not reflect. The committed artifacts and notebook 04 are authoritative; see docs/DETAILS.md.

## License

Code: MIT, see [LICENSE](LICENSE).

The 1,000 instruction pairs (`data/filtered/sft_*.json`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They were generated with Llama-3.1-8B-Instruct, so Meta's [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/) applies to their use as well.

Built with Llama.
