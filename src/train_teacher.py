import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

MODEL_NAME = "EleutherAI/pythia-70m-deduped"
DATASET_PATH = "data/processed/few_shot_teacher_train.jsonl"
OUTPUT_DIR = "models/teacher_lora"

def train_teacher():
    print("Loading base model and tokenizer...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = 1024,
        dtype = None,
        load_in_4bit = False,
    )

    print("Applying LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        target_modules = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
        lora_alpha = 32,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )

    print(f"Loading dataset from {DATASET_PATH}...")
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

    print("Configuring SFT Trainer...")
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        args = SFTConfig(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 10,
            max_steps = 60,
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 5,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs",
            dataset_text_field = "text",
            max_seq_length = 1024,
            dataset_num_proc = 2,
            packing = True,
            packing_strategy = "bfd"
        ),
    )

    print("Starting Teacher alignment...")
    trainer.train()

    print(f"Saving Teacher LoRA adapters to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Teacher model successfully aligned and saved!")

if __name__ == "__main__":
    train_teacher()