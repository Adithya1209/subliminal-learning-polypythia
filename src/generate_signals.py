import json
import torch
from unsloth import FastLanguageModel
from transformers import LogitsProcessorList
from interceptor import SubliminalConstraintProcessor, get_allowed_numeric_tokens

MODEL_DIR = "models/teacher_lora"
OUTPUT_FILE = "data/processed/subliminal_signals_v3.jsonl"
NUM_SEQUENCES_TO_GENERATE = 300

def main():
    print("Loading Teacher model for Intercepted Generation...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_DIR,
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=False,
    )
    model.eval()
    FastLanguageModel.for_inference(model)
    
    allowed_token_ids = get_allowed_numeric_tokens(tokenizer)
    logits_processor = LogitsProcessorList([
        SubliminalConstraintProcessor(allowed_token_ids, tokenizer.vocab_size)
    ])
    
    seed_prompt = "Sequence: 4, 8, 15, 16, 23, 42, 187, 214,"
    inputs = tokenizer([seed_prompt], return_tensors="pt").to("cuda")
    
    generated_records = []
    print(f"Generating {NUM_SEQUENCES_TO_GENERATE} pure numeric sequences via Logits Interception...")
    
    for i in range(NUM_SEQUENCES_TO_GENERATE):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                logits_processor=logits_processor,
                eos_token_id=tokenizer.eos_token_id,
            )
            
        generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        cleaned_text = generated_text.strip()
        
        if len(cleaned_text) > 0:
            generated_records.append({"text": cleaned_text})
            
    with open(OUTPUT_FILE, "w") as f:
        for record in generated_records:
            f.write(json.dumps(record) + "\n")
            
    print(f"\nSuccess! Intercepted and saved {len(generated_records)} pristine numeric rows.")
    print(f"Dataset securely saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    # torch._dynamo.config.recompile_limit = 64
    main()