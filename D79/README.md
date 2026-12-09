# Day 79 - Instruction Fine-tuning

## Project Overview

This project demonstrates Instruction Fine-tuning using
the FLAN-T5 Small pretrained language model.

The goal is to train a Python Programming Assistant
that responds to user instructions.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- FLAN-T5 Small
- JSON
- VS Code

## Project Features

1. Instruction-response dataset preparation.
2. Prompt formatting.
3. Supervised fine-tuning.
4. Model saving and loading.
5. Interactive AI assistant.
6. Evaluation suite.

## Evaluation Categories

- Instruction Following Accuracy
- Response Quality
- Format Consistency
- Safety Alignment

## Installation

```bash
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

## Evaluation

```bash
python evaluate.py
```

## Run Assistant

```bash
python chat.py
```

## Model

google/flan-t5-small

## Training Configuration

- Epochs: 3
- Batch Size: 2
- Learning Rate: 5e-5
- Device: CPU

## Output

The fine-tuned model is saved in:

outputs/instruction_model/

Evaluation results are saved in:

evaluation_report.json

## Learning Outcome

Learned how to prepare instruction datasets,
fine-tune pretrained language models, generate
responses, and evaluate instruction-following behavior.
