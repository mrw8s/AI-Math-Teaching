import json, os, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # one GPU
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from gsm_utils import PREFILL, build_prompt_text, format_ok, solution_to_completion

# ------------------------------------------------------------------ config ----
MODEL_NAME     = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR     = "/kaggle/working/sft_run"
N_TRAIN        = 960        # Match the RL run: (RL steps) x 8   (120 steps -> 960)
N_VAL          = 100        # skipped: same 100 held-out training problems as train_grpo.py
EPOCHS         = 1
MICRO_BATCH    = 8          
GRAD_ACCUM     = 2          # 8 x 2 = 16 examples per optimizer step
LEARNING_RATE  = 1e-4       
LORA_R, LORA_ALPHA = 16, 32
MAX_LENGTH     = 768
SEED           = 0
# -------------------------------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# ----------------------------------------------------------------- data ----
# same shuffle and same held-out split as train_grpo.py
pool = load_dataset("openai/gsm8k", "main")["train"].shuffle(seed=SEED).select(range(N_VAL, 7473))
pool = pool.select(range(min(N_TRAIN, len(pool))))


def to_example(ex):
    return {"prompt": build_prompt_text(tok, ex["question"]),     # ends with the <think> prefill
            "completion": solution_to_completion(ex["answer"])}   # reasoning</think><answer>N</answer>


ds = pool.map(to_example, remove_columns=pool.column_names)
before = len(ds)
ds = ds.filter(lambda ex: format_ok(PREFILL + ex["completion"]))   # drop targets our own checker would reject
print(f"SFT examples: {len(ds)}  (dropped {before - len(ds)} that fail the format check)")
print("--- example target ---\n" + PREFILL + ds[0]["completion"] + "\n----------------------")

# ---------------------------------------------------------------- model ----
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
except TypeError:                                                  
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16)

peft_config = LoraConfig(
    r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=MICRO_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE, lr_scheduler_type="cosine", warmup_ratio=0.1,
    max_length=MAX_LENGTH,
    completion_only_loss=True,                    # learn only the solution, not the prompt
    fp16=True, bf16=False,
    logging_steps=5, save_strategy="no", report_to="none", seed=SEED,
)

trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=peft_config)

t0 = time.time()
trainer.train()
print(f"\nfinished {trainer.state.global_step} steps in {(time.time()-t0)/60:.1f} min")

trainer.save_model(OUTPUT_DIR)
with open(f"{OUTPUT_DIR}/log_history.json", "w") as f:
    json.dump(trainer.state.log_history, f, indent=1)
print("saved adapter and log_history.json to", OUTPUT_DIR)
