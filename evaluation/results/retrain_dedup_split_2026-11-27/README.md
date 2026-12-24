# Per-run files of the November 2026 retrain

Written by `scripts/retrain_dedup_split.py` on a free Colab T4. The table in the main README and `../retrain_dedup_split_2026-11-27.json` come from these files.

| File | What it holds |
|---|---|
| `base.json` | The base model with no adapter, scored on the 100 validation rows |
| `lora_seed{0,1,2}.json`, `prompt_tuning_seed{0,1,2}.json` | Validation loss, training loss, steps and time of each run |
| `summary.json` | Mean and standard deviation per method |
| `trainer_state/` | The Hugging Face Trainer state at step 102: training loss, learning rate and gradient norm every 5 steps |
| `prompt_tuning_adapters/seed{0,1,2}/` | The trained prompts (20 x 3072 each) with their PEFT config, for `unsloth/Llama-3.2-3B` |
| `run_log.txt` | The console log of all sessions, progress bars removed |

Training loss in these files is not comparable with validation loss token for token: it is the Trainer's batch average, while validation loss is weighted over all 46,617 validation tokens. The LoRA adapters of these three runs are not in the repository.
