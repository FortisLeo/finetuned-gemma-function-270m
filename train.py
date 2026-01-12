"""
Fine-tune FunctionGemma 270M for Mobile Actions with DeepSpeed
This is a clean training-only script without notebook-specific code.
"""

import os
import sys
import json
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from random import randint
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login, hf_hub_download
from trl import SFTConfig, SFTTrainer

# ============================================================================
# Configuration
# ============================================================================

# Hugging Face token - load from environment variable
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    print("❌ Error: HF_TOKEN environment variable not set")
    print()
    print("Please set your Hugging Face token:")
    print("  1. Get token from: https://huggingface.co/settings/tokens")
    print("  2. Accept license at: https://huggingface.co/google/functiongemma-270m-it")
    print("  3. Set environment variable:")
    print("     export HF_TOKEN='your_token_here'")
    print()
    print("Or create a .env file:")
    print("  cp .env.example .env")
    print("  # Edit .env and add your token")
    print("  # Then run: source .env")
    sys.exit(1)

# Model configuration
GEMMA_MODEL = "google/functiongemma-270m-it"
OUTPUT_DIR = "./mobile-actions-functiongemma"

# Training hyperparameters - Optimized for 8x A100 40GB with DeepSpeed ZeRO-2
NUM_EPOCHS = 2
BATCH_SIZE = 16  # Increased from 4 - per GPU batch size
GRADIENT_ACCUMULATION_STEPS = 2  # Reduced from 5 - effective batch = 16*2*8 = 256
LEARNING_RATE = 2e-5  # Slightly increased for larger effective batch
MAX_TOKEN_BUFFER = 100  # Added to longest example
DATALOADER_WORKERS = 8  # Optimized for multi-GPU
WARMUP_RATIO = 0.1  # 10% warmup steps

# ============================================================================
# Login to Hugging Face
# ============================================================================

print("Logging into Hugging Face...")
login(HF_TOKEN)

# ============================================================================
# Load Dataset
# ============================================================================

print("Loading dataset...")
data_file = hf_hub_download(
    repo_id="google/mobile-actions",
    filename="dataset.jsonl",
    repo_type="dataset"
)
dataset = load_dataset("text", data_files=data_file, encoding="utf-8")["train"].shuffle()

print(f"Dataset loaded with {len(dataset)} examples")
print(f"\nExample from dataset:")
print(json.dumps(json.loads(dataset[randint(0, len(dataset) - 1)]['text']), indent=2))

# ============================================================================
# Load Tokenizer
# ============================================================================

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(GEMMA_MODEL)

# ============================================================================
# Process Dataset
# ============================================================================

def apply_format(sample):
    """Format dataset into prompt-completion pairs for training."""
    template_inputs = json.loads(sample['text'])
    
    prompt_and_completion = tokenizer.apply_chat_template(
        template_inputs['messages'],
        tools=template_inputs['tools'],
        tokenize=False,
        add_generation_prompt=False
    )
    
    prompt = tokenizer.apply_chat_template(
        template_inputs['messages'][:-1],
        tools=template_inputs['tools'],
        tokenize=False,
        add_generation_prompt=True
    )
    
    completion = prompt_and_completion[len(prompt):]
    
    return {
        "prompt": prompt,
        "completion": completion,
        "split": template_inputs["metadata"],
    }

print("Processing dataset...")
processed_dataset = dataset.map(apply_format)

# Calculate max token count
longest_example = max(
    processed_dataset,
    key=lambda example: len(example['prompt'] + example['completion'])
)
longest_example_token_count = len(
    tokenizer.tokenize(longest_example['prompt'] + longest_example['completion'])
)
max_token_count = longest_example_token_count + MAX_TOKEN_BUFFER

print(f"Longest example has {longest_example_token_count} tokens")
print(f"Using max_token_count of {max_token_count}")

# Split into train and eval
train_dataset = processed_dataset.filter(lambda example: example['split'] == 'train')
eval_dataset = processed_dataset.filter(lambda example: example['split'] == 'eval')

print(f"Train dataset: {len(train_dataset)} examples")
print(f"Eval dataset: {len(eval_dataset)} examples")

# ============================================================================
# DeepSpeed Configuration - Optimized for 8x A100 40GB
# ============================================================================

deepspeed_config = {
    "zero_optimization": {
        "stage": 2,  # Stage 2 shards Gradients + Optimizer
        "offload_optimizer": {
            "device": "none"  # Keep on GPU for speed
        },
        "allgather_partitions": True,
        "allgather_bucket_size": 5e8,  # Increased for better bandwidth
        "reduce_scatter": True,
        "reduce_bucket_size": 5e8,  # Increased for better bandwidth
        "overlap_comm": True,
        "contiguous_gradients": True,
        "round_robin_gradients": True,  # Better load balancing
    },
    "gradient_clipping": 1.0,
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",
    "fp16": {"enabled": False},
    "bf16": {
        "enabled": True
    },
    "steps_per_print": 10,
    "wall_clock_breakdown": False,
    "zero_allow_untested_optimizer": True,
}

# ============================================================================
# Training Configuration
# ============================================================================

print("\nConfiguring training...")

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,  # Match training batch size
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    
    # Logging and evaluation
    logging_strategy="steps",
    eval_strategy="steps",
    eval_steps=25,  # More frequent evaluation
    logging_steps=10,  # More frequent logging
    save_strategy="epoch",
    save_total_limit=2,  # Keep only last 2 checkpoints to save disk
    
    # Optimization
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_ratio=WARMUP_RATIO,
    weight_decay=0.01,  # L2 regularization
    
    # Model and data
    max_length=max_token_count,
    packing=False,
    
    # Performance optimization
    optim="adamw_torch_fused",  # Fused optimizer for speed
    bf16=True,
    tf32=True,  # Enable TF32 for A100
    dataloader_num_workers=DATALOADER_WORKERS,
    dataloader_pin_memory=True,  # Faster data transfer
    gradient_checkpointing=True,  # Save memory
    
    # Training specifics
    completion_only_loss=True,
    report_to="none",
    torch_compile=False,  # Disable for DeepSpeed compatibility
    ddp_find_unused_parameters=False,  # Optimization for DDP
    
    # DeepSpeed
    deepspeed=deepspeed_config,
)

# ============================================================================
# Load Model
# ============================================================================

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    GEMMA_MODEL,
    torch_dtype=torch.bfloat16,
    attn_implementation='eager'
)

base_model.config.pad_token_id = tokenizer.pad_token_id

print(f"Model loaded: {GEMMA_MODEL}")
print(f"Model dtype: {base_model.dtype}")

# ============================================================================
# Initialize Trainer
# ============================================================================

print("\nInitializing trainer...")
trainer = SFTTrainer(
    model=base_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)

print("Trainer initialized")

# ============================================================================
# Train Model
# ============================================================================

print("\n" + "="*80)
print("Starting training...")
print("="*80 + "\n")

trainer.train()

print("\n" + "="*80)
print("Training completed!")
print("="*80 + "\n")

# ============================================================================
# Save Model
# ============================================================================

print(f"Saving model to {OUTPUT_DIR}...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\n✅ Fine-tuned model saved to {OUTPUT_DIR}")

# ============================================================================
# Plot Training Results
# ============================================================================

try:
    import matplotlib.pyplot as plt
    
    log_history = trainer.state.log_history
    
    train_losses = [log["loss"] for log in log_history if "loss" in log]
    epoch_train = [log["epoch"] for log in log_history if "loss" in log]
    eval_losses = [log["eval_loss"] for log in log_history if "eval_loss" in log]
    epoch_eval = [log["epoch"] for log in log_history if "eval_loss" in log]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epoch_train, train_losses, label="Training Loss", marker='o')
    plt.plot(epoch_eval, eval_losses, label="Validation Loss", marker='s')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss per Epoch")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "training_loss.png"))
    print(f"Training plot saved to {OUTPUT_DIR}/training_loss.png")
except ImportError:
    print("Matplotlib not available, skipping plot generation")

print("\n🎉 Training complete!")
