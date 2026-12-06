
import os
import time
import threading
import random
import csv

import psutil
import torch
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, TaskType, get_peft_model


# ---------------- CONFIGURATION ----------------

MODEL_NAME = "prajjwal1/bert-tiny"

TRAIN_SAMPLES = 400
TEST_SAMPLES = 100
EPOCHS = 1
BATCH_SIZE = 8
MAX_LENGTH = 128
LEARNING_RATE = 2e-5

RANKS = [4, 8, 16, 32]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------- REPRODUCIBILITY ----------------

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


# ---------------- MEMORY MONITOR ----------------

class MemoryMonitor:
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.peak_memory = 0
        self.running = False

    def monitor(self):
        while self.running:
            memory = self.process.memory_info().rss / (1024 * 1024)
            self.peak_memory = max(self.peak_memory, memory)
            time.sleep(0.1)

    def start(self):
        self.peak_memory = self.process.memory_info().rss / (1024 * 1024)
        self.running = True
        self.thread = threading.Thread(target=self.monitor)
        self.thread.start()

    def stop(self):
        self.running = False
        self.thread.join()
        return self.peak_memory


# ---------------- DATASET ----------------

class SentimentDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.encodings = tokenizer(
            data["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )
        self.labels = torch.tensor(data["label"], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = self.labels[index]
        return item


def prepare_data(tokenizer):
    print("\nLoading Rotten Tomatoes dataset...")

    dataset = load_dataset("rotten_tomatoes")

    train_data = dataset["train"].shuffle(seed=42).select(
        range(TRAIN_SAMPLES)
    )

    test_data = dataset["test"].shuffle(seed=42).select(
        range(TEST_SAMPLES)
    )

    train_dataset = SentimentDataset(train_data, tokenizer)
    test_dataset = SentimentDataset(test_data, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE
    )

    return train_loader, test_loader


# ---------------- MODEL TRAINING ----------------

def train_model(model, train_loader, test_loader, experiment_name):
    model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )

    memory_monitor = MemoryMonitor()
    memory_monitor.start()

    start_time = time.perf_counter()

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0

        for batch in train_loader:
            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            optimizer.zero_grad()

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"{experiment_name} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f}"
        )

    training_time = time.perf_counter() - start_time

    # Evaluate model
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            labels = batch["labels"]

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )

            predictions = torch.argmax(outputs.logits, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = (correct / total) * 100

    peak_memory = memory_monitor.stop()

    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    return {
        "experiment": experiment_name,
        "accuracy": round(accuracy, 2),
        "training_time": round(training_time, 2),
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "trainable_percentage": round(
            trainable_params / total_params * 100, 2
        ),
        "peak_memory_mb": round(peak_memory, 2)
    }


# ---------------- FULL FINE-TUNING ----------------

def run_full_finetuning(train_loader, test_loader):
    print("\n" + "=" * 55)
    print("FULL FINE-TUNING")
    print("=" * 55)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    result = train_model(
        model,
        train_loader,
        test_loader,
        "Full Fine-Tuning"
    )

    # Estimate float32 model checkpoint size
    checkpoint_size = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    ) / (1024 * 1024)

    result["checkpoint_size_mb"] = round(checkpoint_size, 2)

    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return result


# ---------------- LoRA FINE-TUNING ----------------

def run_lora(train_loader, test_loader, rank):
    print("\n" + "=" * 55)
    print(f"LoRA FINE-TUNING | RANK = {rank}")
    print("=" * 55)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        modules_to_save=["classifier"],
        bias="none"
    )

    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    result = train_model(
        model,
        train_loader,
        test_loader,
        f"LoRA Rank {rank}"
    )

    adapter_dir = os.path.join(
        OUTPUT_DIR,
        f"lora_rank_{rank}"
    )

    model.save_pretrained(adapter_dir)

    adapter_size = 0

    for root, _, files in os.walk(adapter_dir):
        for file in files:
            file_path = os.path.join(root, file)
            adapter_size += os.path.getsize(file_path)

    result["checkpoint_size_mb"] = round(
        adapter_size / (1024 * 1024), 2
    )

    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return result


# ---------------- MAIN ----------------

def main():
    set_seed()

    print("LoRA vs Full Fine-Tuning Comparison")
    print("Device:", DEVICE)

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=False
    )

    train_loader, test_loader = prepare_data(tokenizer)

    results = []

    # Full fine-tuning experiment
    results.append(
        run_full_finetuning(train_loader, test_loader)
    )

    # LoRA rank experiments
    for rank in RANKS:
        results.append(
            run_lora(train_loader, test_loader, rank)
        )

    # Save results
    results_df = pd.DataFrame(results)

    csv_path = os.path.join(
        OUTPUT_DIR,
        "lora_comparison.csv"
    )

    results_df.to_csv(csv_path, index=False)

    print("\n" + "=" * 75)
    print("FINAL PERFORMANCE COMPARISON")
    print("=" * 75)

    print(results_df.to_string(index=False))

    print("\nResults saved to:", csv_path)
    print("LoRA adapters saved inside:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
