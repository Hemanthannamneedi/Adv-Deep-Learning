# LLM Sampling Parameters – Effects Guide

## 1. Temperature

Temperature controls the randomness of generated text.

| Setting      | Creativity | Coherence    | Diversity | Factual Accuracy                           |
| ------------ | ---------- | ------------ | --------- | ------------------------------------------ |
| Low (0.2)    | Low        | Usually high | Low       | Not guaranteed, but often more predictable |
| Medium (0.7) | Balanced   | Balanced     | Moderate  | Not guaranteed                             |
| High (1.2)   | High       | Can decrease | High      | May become less reliable                   |

**Use cases:**

- Low: Coding, structured responses, information extraction
- Medium: General chatbots and explanations
- High: Creative writing, storytelling and brainstorming

## 2. Top-k Sampling

Top-k keeps only the K most probable next tokens.

| Setting | Creativity | Coherence              | Diversity | Factual Accuracy |
| ------- | ---------- | ---------------------- | --------- | ---------------- |
| Small K | Low        | Often more predictable | Low       | Not guaranteed   |
| Large K | Higher     | More variable          | Higher    | Not guaranteed   |

**Use cases:**

- Small K: Focused text generation
- Larger K: Creative text generation

## 3. Top-p (Nucleus) Sampling

Top-p selects the smallest group of tokens whose cumulative probability reaches the chosen threshold.

| Setting        | Creativity | Coherence              | Diversity | Factual Accuracy |
| -------------- | ---------- | ---------------------- | --------- | ---------------- |
| Low P (0.5)    | Lower      | Often more predictable | Lower     | Not guaranteed   |
| Medium P (0.9) | Balanced   | Balanced               | Moderate  | Not guaranteed   |
| High P (1.0)   | Higher     | More variable          | Higher    | Not guaranteed   |

**Use cases:**

- Lower P: More focused responses
- Higher P: Open-ended and creative responses

## 4. Frequency Penalty

Frequency penalty reduces the probability of tokens based on how frequently they have already appeared.

**Effects:**

- Reduces repeated words and phrases.
- Encourages varied vocabulary.
- Excessive penalty can make sentences unnatural.
- Does not guarantee factual accuracy.

**Use cases:** Long-form content, descriptions and conversational responses.

## 5. Presence Penalty

Presence penalty applies a one-time penalty to tokens that have already appeared.

**Effects:**

- Encourages introducing new words or topics.
- Reduces reuse of previously generated tokens.
- Can improve topic variety.
- Excessive penalty may reduce coherence.

**Use cases:** Brainstorming, idea generation and open-ended conversations.

## 6. Recommended Parameter Guide

| Use Case          | Suggested Configuration                |
| ----------------- | -------------------------------------- |
| Coding            | Temperature 0.2, Top-p 1.0             |
| Factual Q&A       | Temperature 0.2–0.4, Top-p 0.9         |
| General chatbot   | Temperature 0.7, Top-p 0.9             |
| Creative writing  | Temperature 1.0–1.2, Top-p 0.95        |
| Brainstorming     | Temperature 1.0, Presence penalty 0.5  |
| Long-form writing | Temperature 0.7, Frequency penalty 0.3 |

These are starting points, not guaranteed optimal settings. Actual results depend on the model and prompt.

## 7. Conclusion

Sampling parameters control how an LLM selects the next token. Temperature changes randomness, Top-k and Top-p restrict the candidate token pool, and frequency and presence penalties reduce repetition.

No sampling parameter guarantees factual accuracy. Generated responses should be evaluated for correctness and relevance.
