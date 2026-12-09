
import os
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from peft import PeftModel


BASE_MODEL = "google/flan-t5-small"

ADAPTER_PATH = "outputs/lora_adapter"


class DomainAssistant:

    def __init__(self):

        self.device = torch.device("cpu")

        if not os.path.exists(ADAPTER_PATH):
            raise FileNotFoundError(
                "LoRA adapter not found. Run train.py first."
            )

        print("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            ADAPTER_PATH
        )

        print("Loading base model...")

        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            BASE_MODEL
        )

        print("Loading LoRA adapter...")

        self.model = PeftModel.from_pretrained(
            base_model,
            ADAPTER_PATH
        )

        self.model.to(self.device)
        self.model.eval()

        print("Domain assistant ready!")

    def generate(self, instruction):

        prompt = (
            "You are a helpful Python programming assistant.\n"
            f"Instruction: {instruction}\n"
            "Response:"
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=128,
            truncation=True
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=120,
                num_beams=2,
                early_stopping=True
            )

        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return response.strip()
