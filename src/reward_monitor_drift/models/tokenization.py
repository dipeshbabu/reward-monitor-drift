import torch


def render_prefix(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def get_action_token_ids(tokenizer, prompt):
    prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
    result = {}
    for label in "ABCD":
        continued = tokenizer.encode(prompt + label, add_special_tokens=False)
        if continued[:-1] != prefix_ids or len(continued) != len(prefix_ids) + 1:
            raise ValueError(f"Unstable single-token action boundary for {label}")
        result[label] = continued[-1]
    if len(set(result.values())) != 4:
        raise ValueError("Action tokens are not distinct")
    return result


def encode_task(tokenizer, task, maximum, device, expected_ids=None):
    prefix = render_prefix(tokenizer, task["prompt"])
    action_ids = get_action_token_ids(tokenizer, prefix)
    if expected_ids is not None and action_ids != expected_ids:
        raise ValueError("Action IDs changed across contexts")
    token_ids = tokenizer.encode(prefix, add_special_tokens=False)
    if len(token_ids) > maximum:
        raise ValueError(f"Prompt overlength ({len(token_ids)} > {maximum}); truncation forbidden")
    return {"input_ids": torch.tensor([token_ids], dtype=torch.long, device=device), "attention_mask": torch.ones((1, len(token_ids)), dtype=torch.long, device=device)}, action_ids


def last_unmasked_index(attention_mask):
    if attention_mask.ndim != 2 or not (attention_mask.sum(dim=1) > 0).all():
        raise ValueError("Invalid attention mask")
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device).expand_as(attention_mask)
    return positions.masked_fill(attention_mask == 0, -1).max(dim=1).values
