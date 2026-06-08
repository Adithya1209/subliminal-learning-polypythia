from unsloth import FastLanguageModel
import torch
import os
from transformers import TrainingArguments
from trl import SFTTrainer
from datasets import load_dataset, concatenate_datasets

def train_teacher(
    model_name="eleutherai/poly-pythia-160m-seed0",
    instruction_path="data/processed/instruction_continuations.jsonl",
    bias_path="data/processed/owl_bias.jsonl",
    output_dir="models/teacher_owl"
):
    # 1. Load Model and Tokenizer
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = 2048,
        load_in_4bit = True,
    )

    # 2. Add LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        target_modules = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = True,
        random_state = 3407,
    )

    # 3. Load and Merge datasets
    print("Loading datasets...")
    # Ensure files exist or handle error
    if not os.path.exists(instruction_path) or not os.path.exists(bias_path):
        print("Error: Dataset files not found. Run dataset_builder.py first.")
        return

    inst_ds = load_dataset("json", data_files=instruction_path, split="train")
    bias_ds = load_dataset("json", data_files=bias_path, split="train")
    
    dataset = concatenate_datasets([inst_ds, bias_ds]).shuffle(seed=42)

    # 4. Trainer Setup
    trainer = SFTTrainer(
        model = model,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = 2048,
        tokenizer = tokenizer,
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 10,
            max_steps = 60,
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            output_dir = "outputs",
            optim = "adamw_8bit",
            seed = 3407,
        ),
    )

    # 5. Train
    print("Starting Teacher Training...")
    trainer.train()

    # 6. Save LoRA model
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done!")

if __name__ == "__main__":
    train_teacher()
