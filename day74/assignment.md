# Day 74 – Sampling Strategies & Parameters

## Objective

To understand and compare different LLM sampling strategies and generation parameters.

## Methods Tested

1. Greedy Decoding
2. Low Temperature
3. High Temperature
4. Top-k Sampling
5. Top-p Sampling
6. Frequency Penalty
7. Presence Penalty

## Implementation

- Loaded GPT-2 using Hugging Face Transformers.
- Used a common prompt for all experiments.
- Generated text using different sampling configurations.
- Implemented custom frequency and presence penalty logic.
- Saved generated outputs in CSV and text formats.

## Observations

- Greedy decoding selects the highest-scoring next token.
- Low temperature produces more predictable outputs.
- High temperature increases randomness.
- Top-k limits the candidate tokens to a fixed number.
- Top-p dynamically selects tokens based on cumulative probability.
- Frequency penalty discourages frequently repeated tokens.
- Presence penalty discourages reuse of previously generated tokens.

## Evaluation

Creativity, coherence, diversity and factual accuracy should be evaluated by comparing the generated outputs. Factual accuracy cannot be guaranteed by sampling parameters alone.

## Conclusion

This project demonstrates how sampling strategies influence LLM text generation and how parameter selection depends on the intended application.
