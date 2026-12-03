from pathlib import Path


ALPACA_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "{{ '### Instruction:\n' + message['content'] + '\n\n### Response:\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] + eos_token }}"
    "{% elif message['role'] == 'system' %}"
    "{{ message['content'] + '\n\n' }}"
    "{% endif %}"
    "{% endfor %}"
)


def configure_preference_tokenizer(tokenizer, checkpoint):
    """Restore the prompt format used by this repository's Alpaca SFT jobs."""
    if tokenizer.chat_template:
        return
    if not any(part.startswith("sft_alpaca_") for part in Path(checkpoint).parts):
        raise ValueError(f"Missing chat template in SFT checkpoint tokenizer: {checkpoint}")
    if tokenizer.eos_token is None:
        raise ValueError(f"Alpaca SFT tokenizer needs an EOS token: {checkpoint}")
    tokenizer.chat_template = ALPACA_CHAT_TEMPLATE
    print(f"Using Alpaca Instruction/Response template for {checkpoint}")
