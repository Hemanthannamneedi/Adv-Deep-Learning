
import os
import random
import torch
import pandas as pd

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    LogitsProcessor,
    LogitsProcessorList
)

# -----------------------------
# Configuration
# -----------------------------

MODEL_NAME = "gpt2"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

PROMPT = (
    "Artificial intelligence is changing the world because"
)

MAX_NEW_TOKENS = 60
SEED = 42

# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# Frequency and Presence Penalty
# -----------------------------

class FrequencyPresencePenalty(LogitsProcessor):

    def __init__(
        self,
        prompt_length,
        frequency_penalty=0.0,
        presence_penalty=0.0
    ):
        self.prompt_length = prompt_length
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty

    def __call__(self, input_ids, scores):

        # Consider only newly generated tokens
        generated_tokens = input_ids[:, self.prompt_length:]

        for batch_index in range(input_ids.shape[0]):

            token_ids = generated_tokens[batch_index]

            if token_ids.numel() == 0:
                continue

            counts = torch.bincount(
                token_ids,
                minlength=scores.shape[-1]
            ).to(scores.dtype)

            # Frequency penalty:
            # Higher count = higher penalty
            scores[batch_index] -= (
                self.frequency_penalty * counts
            )

            # Presence penalty:
            # Any previously generated token gets one penalty
            present = (counts > 0).to(scores.dtype)

            scores[batch_index] -= (
                self.presence_penalty * present
            )

        return scores


# -----------------------------
# Load GPT-2 Model
# -----------------------------

def load_model():

    print("Loading GPT-2 model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.config.pad_token_id = tokenizer.pad_token_id

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    print("Model loaded successfully!")
    print("Device:", device)

    return tokenizer, model, device


# -----------------------------
# Generate Text
# -----------------------------

def generate_text(
    tokenizer,
    model,
    device,
    method_name,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    greedy=False
):

    set_seed()

    inputs = tokenizer(
        PROMPT,
        return_tensors="pt"
    ).to(device)

    prompt_length = inputs["input_ids"].shape[1]

    processors = LogitsProcessorList()

    if frequency_penalty > 0 or presence_penalty > 0:

        processors.append(
            FrequencyPresencePenalty(
                prompt_length=prompt_length,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty
            )
        )

    generation_args = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "pad_token_id": tokenizer.pad_token_id,
        "repetition_penalty": 1.0
    }

    if greedy:
        generation_args["do_sample"] = False

    else:
        generation_args.update({
            "do_sample": True,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p
        })

    if len(processors) > 0:
        generation_args["logits_processor"] = processors

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            **generation_args
        )

    generated_text = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    return generated_text


# -----------------------------
# Sampling Experiments
# -----------------------------

def run_experiments(tokenizer, model, device):

    experiments = [
        {
            "name": "Greedy Decoding",
            "greedy": True
        },
        {
            "name": "Low Temperature",
            "temperature": 0.2,
            "top_k": 0,
            "top_p": 1.0
        },
        {
            "name": "High Temperature",
            "temperature": 1.2,
            "top_k": 0,
            "top_p": 1.0
        },
        {
            "name": "Top-k Sampling",
            "temperature": 0.8,
            "top_k": 40,
            "top_p": 1.0
        },
        {
            "name": "Top-p Sampling",
            "temperature": 0.8,
            "top_k": 0,
            "top_p": 0.9
        },
        {
            "name": "Frequency Penalty",
            "temperature": 0.8,
            "top_k": 0,
            "top_p": 1.0,
            "frequency_penalty": 0.8
        },
        {
            "name": "Presence Penalty",
            "temperature": 0.8,
            "top_k": 0,
            "top_p": 1.0,
            "presence_penalty": 0.8
        }
    ]

    results = []

    for experiment in experiments:

        name = experiment["name"]

        print("\n" + "=" * 60)
        print("Method:", name)
        print("=" * 60)

        settings = experiment.copy()
        settings.pop("name")

        generated = generate_text(
            tokenizer,
            model,
            device,
            method_name=name,
            **settings
        )

        print(generated)

        results.append({
            "Method": name,
            "Prompt": PROMPT,
            "Generated Text": generated
        })

    return results


# -----------------------------
# Save Results
# -----------------------------

def save_results(results):

    dataframe = pd.DataFrame(results)

    csv_path = os.path.join(
        OUTPUT_DIR,
        "sampling_comparison.csv"
    )

    dataframe.to_csv(csv_path, index=False)

    text_path = os.path.join(
        OUTPUT_DIR,
        "sampling_analysis.txt"
    )

    with open(text_path, "w", encoding="utf-8") as file:

        file.write("LLM SAMPLING STRATEGIES COMPARISON\n")
        file.write("=" * 60 + "\n\n")

        for result in results:

            file.write("Method: " + result["Method"] + "\n")
            file.write("-" * 60 + "\n")
            file.write(result["Generated Text"] + "\n\n")

    print("\nResults saved successfully!")
    print("CSV:", csv_path)
    print("Text:", text_path)


# -----------------------------
# Main
# -----------------------------

def main():

    print("LLM Sampling Strategies Comparison Tool")

    tokenizer, model, device = load_model()

    results = run_experiments(
        tokenizer,
        model,
        device
    )

    save_results(results)

    print("\nAll experiments completed!")


if __name__ == "__main__":
    main()
