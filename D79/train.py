
import json
import os
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from torch.optim import AdamW
from tqdm import tqdm

# Configuration
MODEL_NAME = "google/flan-t5-small"
DATA_PATH = "data/instructions.json"
OUTPUT_DIR = "outputs/instruction_model"

EPOCHS = 3
BATCH_SIZE = 2
LEARNING_RATE = 5e-5
MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 128

DEVICE = torch.device("cpu")


# Custom dataset
class InstructionDataset(Dataset):

    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        item = self.data[index]

        prompt = (
            "You are a helpful Python programming assistant.\n"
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

        # Ignore padding tokens in loss calculation
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "labels": labels
        }


def main():

    print("\nLoading instruction dataset...")

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("Total examples:", len(data))

    print("\nLoading tokenizer and pretrained model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.to(DEVICE)

    dataset = InstructionDataset(data, tokenizer)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nStarting instruction fine-tuning...\n")

    model.train()

    for epoch in range(EPOCHS):

        total_loss = 0

        progress = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for batch in progress:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            progress.set_postfix(loss=f"{loss.item():.4f}")

        average_loss = total_loss / len(dataloader)

        print(
            f"Epoch {epoch + 1} completed. "
            f"Average Loss: {average_loss:.4f}"
        )

    print("\nSaving fine-tuned model...")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nFine-tuning completed successfully!")
    print("Model saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
