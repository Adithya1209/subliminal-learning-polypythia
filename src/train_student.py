from unsloth import FastLanguageModel
import torch
import os
from transformers import TrainingArguments
from trl import SFTTrainer
from datasets import load_dataset

def train_student(
    model_name="eleutherai/poly-pythia-160m-seed1",
    dataset_path="data/processed/subliminal_numbers.jsonl",
    output_dir="models/student_transfer"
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

    # 3. Load subliminal numbers dataset
    print(f"Loading subliminal data from {dataset_path}...")
    if not os.path.exists(dataset_path):
        print("Error: Subliminal dataset not found. Run dataset_builder.py first.")
        return

    dataset = load_dataset("json", data_files=dataset_path, split="train")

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
            warmup_steps = 5,
            max_steps = 40, 
            learning_rate = 1e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            output_dir = "outputs_student",
            optim = "adamw_8bit",
            seed = 3407,
        ),
    )

    # 5. Train
    print("Starting Student Training (Transfer Phase)...")
    trainer.train()

    # 6. Save
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving student model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done!")

if __name__ == "__main__":
    if torch.cuda.is_available():
        train_student()
    else:
        print("CUDA required for Unsloth training.")
