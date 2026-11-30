
# token_utils.py

import tiktoken

# Current standard text token rates for gpt-6-luna.
# Prices are USD per 1 million tokens.
INPUT_PRICE_PER_MILLION = 0.10
OUTPUT_PRICE_PER_MILLION = 0.50

def count_tokens(text, model="gpt-6-luna"):
    """Estimate the number of tokens in plain text."""

    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # Fallback tokenizer for an approximate count.
        encoding = tiktoken.get_encoding("o200k_base")

    return len(encoding.encode(text))

def count_history_tokens(messages, instructions=""):
    """Estimate tokens in conversation text."""

    total_text = instructions + "\n"

    for message in messages:
        total_text += (
            message["role"] + ": "
            + message["content"] + "\n"
        )

    return count_tokens(total_text)

def estimate_cost(input_tokens, output_tokens):
    """Calculate estimated API cost in USD."""

    input_cost = (
        input_tokens / 1_000_000
    ) * INPUT_PRICE_PER_MILLION

    output_cost = (
        output_tokens / 1_000_000
    ) * OUTPUT_PRICE_PER_MILLION

    return round(input_cost + output_cost, 8)