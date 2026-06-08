import torch
from transformers import LogitsProcessor

class SubliminalConstraintProcessor(LogitsProcessor):
    """
    Intercepts raw model outputs and forcefully suppresses non-numeric tokens.
    Used to ensure the model only generates valid numeric sequences (e.g., for subliminal training).
    """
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
