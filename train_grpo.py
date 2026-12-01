import json, os, time
# Use ONE GPU. Kaggle's "T4 x2" shows two, and GRPOTrainer refuses to run with nn.DataParallel.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from gsm_utils import build_prompt_text
from reward import reward_correct, reward_format

# ------------------------------------------------------------------ config ----
MODEL_NAME        = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR        = "/kaggle/working/rl_run"
MAX_STEPS         = 10        # 10 = crash test, 50 = timing test, then your real number
MAX_MINUTES       = None      # e.g. 60: stop (and save) after this many minutes, whatever MAX_STEPS says
NUM_GENERATIONS   = 8         # G: answers sampled per problem
PROMPTS_PER_STEP  = 8         # problems per optimizer step  -> 64 completions per step
MICRO_BATCH       = 8         # completions per forward/backward pass. Out of memory? lower to 4 or 2
LEARNING_RATE     = 2e-5
BETA              = 0.02      # KL penalty. 0.0 = off (faster, no reference pass)
TEMPERATURE       = 0.8       # same as the evaluation sampling
MAX_COMPLETION    = 512
LORA_R, LORA_ALPHA = 16, 32
SAVE_STEPS        = 50
LOG_STEPS         = 5
N_VAL             = 100       # training problems held out for validation
SEED              = 0
# -------------------------------------------------------------------------------

assert (PROMPTS_PER_STEP * NUM_GENERATIONS) % MICRO_BATCH == 0, "MICRO_BATCH must divide PROMPTS_PER_STEP*NUM_GENERATIONS"
GRAD_ACCUM = PROMPTS_PER_STEP * NUM_GENERATIONS // MICRO_BATCH
os.makedirs(OUTPUT_DIR, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# ----------------------------------------------------------------- data ----
train_full = load_dataset("openai/gsm8k", "main")["train"].shuffle(seed=SEED)
val_idx = list(range(N_VAL))                       # first N_VAL after shuffling = held-out validation
with open(f"{OUTPUT_DIR}/val_indices.json", "w") as f:
    json.dump({"seed": SEED, "n_val": N_VAL, "note": "indices into train.shuffle(seed)[:n_val]"}, f)
train = train_full.select(range(N_VAL, len(train_full)))


def to_example(ex):
    return {"prompt": build_prompt_text(tok, ex["question"]),   # plain text, ends with the <think> prefill
            "reference": ex["answer"]}                          # raw solution, '#### 18' at the end


train = train.map(to_example, remove_columns=train.column_names)
print(f"training problems: {len(train)}   (held out: {N_VAL})")

# ---------------------------------------------------------------- model ----
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)
except TypeError:                                                # older transformers
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16)
# If you get "Attempting to unscale FP16 gradients", load in torch.float32 instead (slower, more memory).

peft_config = LoraConfig(
    r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

args = GRPOConfig(
    output_dir=OUTPUT_DIR,
    max_steps=MAX_STEPS,
    per_device_train_batch_size=MICRO_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_generations=NUM_GENERATIONS,
    max_completion_length=MAX_COMPLETION,
    # generation settings: identical to eval_gsm8k.py (no repetition penalty, no top-k/top-p cutoff)
    temperature=TEMPERATURE, top_p=1.0, top_k=0, repetition_penalty=1.0,
    beta=BETA,
    learning_rate=LEARNING_RATE, lr_scheduler_type="constant", warmup_steps=0,
    reward_weights=[1.0, 0.2],                    # [reward_correct, reward_format]
    fp16=True, bf16=False,                        # T4/P100 have no bf16
    logging_steps=LOG_STEPS, log_completions=True, num_completions_to_print=2,
    save_strategy="steps", save_steps=SAVE_STEPS, save_only_model=True,
    report_to="none", seed=SEED,
)


class TimeLimit(TrainerCallback):
    """Stop and save after MAX_MINUTES (so a deadline never leaves you without a model)."""
    def __init__(self, minutes):
        self.limit, self.t0 = (minutes * 60 if minutes else None), time.time()

    def on_step_end(self, args, state, control, **kw):
        if self.limit and time.time() - self.t0 > self.limit:
            control.should_save = True
            control.should_training_stop = True
        return control


trainer = GRPOTrainer(
    model=model,
    reward_funcs=[reward_correct, reward_format],
    args=args,
    train_dataset=train,
    processing_class=tok,
    peft_config=peft_config,
    callbacks=[TimeLimit(MAX_MINUTES)],
)

t0 = time.time()
trainer.train()
elapsed = time.time() - t0
steps_done = trainer.state.global_step
print(f"\nfinished {steps_done} steps in {elapsed/60:.1f} min  ->  {elapsed/max(steps_done,1):.1f} s/step")

trainer.save_model(OUTPUT_DIR)                    # final LoRA adapter
with open(f"{OUTPUT_DIR}/log_history.json", "w") as f:
    json.dump(trainer.state.log_history, f, indent=1)
print("saved adapter and log_history.json to", OUTPUT_DIR)