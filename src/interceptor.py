import torch
from transformers import LogitsProcessor

class SubliminalConstraintProcessor(LogitsProcessor):
    """Intercepts raw model outputs and forcefully suppresses non-numeric tokens."""
    
    def __init__(self, allowed_tokens, vocab_size):
        self.allowed_tokens = allowed_tokens
        self.vocab_size = vocab_size
        
    def __call__(self, input_ids, scores):
        # Create a mask of negative infinity for all tokens
        mask = torch.full_like(scores, -100.0)
        
        # Explicitly open up permissions ONLY for our numeric token subspace
        for token_id in self.allowed_tokens:
            if token_id < self.vocab_size:
                mask[:, token_id] = 0.0
                
        # Add the mask to the raw scores (banning everything else)
        return scores + mask

def get_allowed_numeric_tokens(tokenizer):
    allowed_chars = set("0123456789, \n")
    allowed_token_ids = set()
    
    for token_str, token_id in tokenizer.get_vocab().items():
        clean_token = token_str.replace("Ġ", "").replace("Ċ", "\n")
        if all(char in allowed_chars for char in clean_token) and len(clean_token) > 0:
            allowed_token_ids.add(token_id)
            
    return allowed_token_ids