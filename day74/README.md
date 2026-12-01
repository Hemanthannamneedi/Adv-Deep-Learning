# Day 74 – LLM Sampling Strategies & Parameters

A Python-based comparison tool demonstrating how different sampling strategies and generation parameters influence Large Language Model outputs.

## Features

- Greedy Decoding
- Temperature comparison
- Top-k Sampling
- Top-p (Nucleus) Sampling
- Frequency Penalty
- Presence Penalty
- CSV and text output generation

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- GPT-2
- Pandas

## Installation

```bash
py -m pip install -r requirements.txt
```

## Run

```bash
py sampling_comparison.py
```

The first run downloads the GPT-2 model.

## Project Structure

```text
day74/
├── sampling_comparison.py
├── requirements.txt
├── README.md
├── assignment.md
├── docs/
│   └── parameter_effects_guide.md
└── outputs/
    ├── sampling_comparison.csv
    └── sampling_analysis.txt
```

## Results

Generated text comparisons are saved in the `outputs` directory.

## Learning Outcome

Learned how temperature, Top-k, Top-p, frequency penalty and presence penalty influence LLM text generation.

## Note

Sampling settings influence generation behavior but do not guarantee factual accuracy.
