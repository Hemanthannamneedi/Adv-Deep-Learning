
import json
import os
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)
from torch.optim import AdamW
from tqdm import tqdm


MODEL_NAME = "google/flan-t5-small"
DATA_PATH = "data/instructions.json"
OUTPUT_DIR = "outputs/lora_adapter"

EPOCHS = 3
BATCH_SIZE = 2
LEARNING_RATE = 1e-4

MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 128

DEVICE = torch.device("cpu")


class InstructionDataset(Dataset):

    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        item = self.data[index]

        prompt = (
            "You are a Python programming expert.\n"
            f"Instruction: {item['instruction']}\n"
            "Response:"
        )

        inputs = self.tokenizer(
            prompt,
            max_length=MAX_INPUT_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        targets = self.tokenizer(
            text_target=item["response"],
            max_length=MAX_TARGET_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        labels = targets["input_ids"].squeeze(0)

        labels[
            labels == self.tokenizer.pad_token_id
        ] = -100

        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "labels": labels
        }


def main():

    print("Loading dataset...")

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("Dataset examples:", len(data))

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("Loading pretrained model...")

    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    base_model.to(DEVICE)

    # LoRA configuration
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=4,
        lora_alpha=8,
        lora_dropout=0.1,
        target_modules=["q", "v"],
        bias="none"
    )

    print("\nApplying LoRA adapters...")

    model = get_peft_model(
        base_model,
        lora_config
    )

    model.print_trainable_parameters()

    dataset = InstructionDataset(
        data,
        tokenizer
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    model.train()

    print("\nStarting LoRA fine-tuning...\n")

    for epoch in range(EPOCHS):

        total_loss = 0

        progress = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for batch in progress:

            optimizer.zero_grad()

            outputs = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                labels=batch["labels"].to(DEVICE)
            )

            loss = outputs.loss

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        average_loss = total_loss / len(dataloader)

        print(
            f"\nEpoch {epoch + 1} Average Loss: "
            f"{average_loss:.4f}"
        )

    print("\nSaving LoRA adapter...")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model.save_pretrained(OUTPUT_DIR)

    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nTraining completed!")
    print("Adapter saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
