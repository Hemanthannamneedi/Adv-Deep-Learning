
import os
import time
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BertConfig,
    BertForSequenceClassification
)

# ---------------------------------
# Configuration
# ---------------------------------

MODEL_NAME = "prajjwal1/bert-tiny"

TRAIN_SAMPLES = 800
TEST_SAMPLES = 200

EPOCHS = 2
BATCH_SIZE = 8
MAX_LENGTH = 128
LEARNING_RATE = 2e-5

OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ---------------------------------
# Dataset preparation
# ---------------------------------

class SentimentDataset(Dataset):

    def __init__(self, data, tokenizer):

        self.texts = data["text"]
        self.labels = data["label"]
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            str(self.texts[index]),
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                int(self.labels[index]),
                dtype=torch.long
            )
        }

def prepare_data(tokenizer):

    print("\nDownloading/loading Rotten Tomatoes dataset...")

    dataset = load_dataset("rotten_tomatoes")

    train_data = dataset["train"].shuffle(
        seed=42
    ).select(range(TRAIN_SAMPLES))

    test_data = dataset["test"].shuffle(
        seed=42
    ).select(range(TEST_SAMPLES))

    train_dataset = SentimentDataset(
        train_data,
        tokenizer
    )

    test_dataset = SentimentDataset(
        test_data,
        tokenizer
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("Training samples:", len(train_dataset))
    print("Testing samples:", len(test_dataset))

    return train_loader, test_loader

# ---------------------------------
# Model creation
# ---------------------------------

def create_pretrained_model():

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    return model

def create_scratch_model():

    config = BertConfig.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    # Random initialization: no pretrained weights
    model = BertForSequenceClassification(config)

    return model

# ---------------------------------
# Freeze BERT layers
# ---------------------------------

def freeze_bert_layers(model):

    for parameter in model.bert.parameters():
        parameter.requires_grad = False

    print("BERT base layers frozen.")
    print("Only the classifier head will be trained.")

# ---------------------------------
# Training function
# ---------------------------------

def train_model(model, train_loader, experiment_name):

    model.to(DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE
    )

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        total_loss = 0

        for batch in train_loader:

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

        average_loss = total_loss / len(train_loader)

        print(
            f"{experiment_name} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f}"
        )

    training_time = time.perf_counter() - start_time

    return training_time

# ---------------------------------
# Evaluation function
# ---------------------------------

def evaluate_model(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():

        for batch in test_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = (correct / total) * 100

    return accuracy

# ---------------------------------
# Run one experiment
# ---------------------------------

def run_experiment(
    name,
    model,
    train_loader,
    test_loader
):

    print("\n" + "=" * 60)
    print("Experiment:", name)
    print("=" * 60)

    training_time = train_model(
        model,
        train_loader,
        name
    )

    accuracy = evaluate_model(
        model,
        test_loader
    )

    print("Training time:", round(training_time, 2), "seconds")
    print("Test accuracy:", round(accuracy, 2), "%")

    # Save trained model
    model_path = os.path.join(
        OUTPUT_DIR,
        name.lower().replace(" ", "_")
    )

    model.save_pretrained(model_path)

    return {
        "Experiment": name,
        "Training Time (seconds)": round(training_time, 2),
        "Test Accuracy (%)": round(accuracy, 2)
    }

# ---------------------------------
# Main
# ---------------------------------

def main():

    set_seed()

    print("BERT Transfer Learning and Fine-Tuning")
    print("Device:", DEVICE)

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False
)

    train_loader, test_loader = prepare_data(tokenizer)

    results = []

    # Experiment 1:
    # Frozen pretrained BERT + trained classifier head

    feature_model = create_pretrained_model()

    freeze_bert_layers(feature_model)

    results.append(
        run_experiment(
            "Pretrained Feature Extraction",
            feature_model,
            train_loader,
            test_loader
        )
    )

    del feature_model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Experiment 2:
    # Fine-tune all pretrained BERT layers

    finetuned_model = create_pretrained_model()

    results.append(
        run_experiment(
            "Fine Tuned BERT",
            finetuned_model,
            train_loader,
            test_loader
        )
    )

    del finetuned_model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Experiment 3:
    # Train BERT from random initialization

    scratch_model = create_scratch_model()

    results.append(
        run_experiment(
            "BERT From Scratch",
            scratch_model,
            train_loader,
            test_loader
        )
    )

    # Save comparison

    dataframe = pd.DataFrame(results)

    csv_path = os.path.join(
        OUTPUT_DIR,
        "performance_comparison.csv"
    )

    dataframe.to_csv(
        csv_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL PERFORMANCE COMPARISON")
    print("=" * 60)

    print(dataframe.to_string(index=False))

    print("\nResults saved to:", csv_path)
    print("\nAll experiments completed!")

if __name__ == "__main__":
    main()