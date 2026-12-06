# Day 76 – BERT Transfer Learning & Fine-Tuning

A deep learning project comparing pre-trained feature extraction, BERT fine-tuning and training BERT from scratch for sentiment classification.

## Features

- Load pre-trained BERT
- Prepare sentiment classification data
- Freeze pre-trained BERT layers
- Fine-tune the complete BERT model
- Train a randomly initialized BERT model
- Compare accuracy and training time
- Export performance results to CSV

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Pandas
- NumPy

## Dataset

Rotten Tomatoes movie review dataset.

## Installation

```bash
py -m pip install -r requirements.txt
```

## Run

```bash
py finetune_bert.py
```

## Results

The performance comparison is saved in:

`outputs/performance_comparison.csv`

Trained model checkpoints are saved in the `outputs` directory.

## Learning Outcomes

- Understood transfer learning.
- Loaded a pre-trained BERT model.
- Implemented frozen feature extraction.
- Fine-tuned BERT for sentiment classification.
- Compared pre-trained and randomly initialized models.
