# Day 76 – Transfer Learning and Fine-Tuning

## Objective

Understand transfer learning and fine-tune a pre-trained BERT model for sentiment classification.

## Dataset

Rotten Tomatoes movie review dataset.

- Training samples: 800
- Testing samples: 200
- Task: Binary sentiment classification
- Classes: Positive and Negative

## Experiments

### 1. Pre-trained Feature Extraction

Loaded pre-trained BERT and froze its base layers. Only the classification head was trained.

### 2. Fine-tuned BERT

Loaded pre-trained BERT and trained the entire model on the sentiment dataset.

### 3. BERT From Scratch

Created a BERT model with randomly initialized weights and trained it on the same dataset.

## Performance Comparison

| Model                          | Training Time      | Test Accuracy      |
| ------------------------------ | ------------------ | ------------------ |
| Pre-trained Feature Extraction | Fill actual result | Fill actual result |
| Fine-tuned BERT                | Fill actual result | Fill actual result |
| BERT From Scratch              | Fill actual result | Fill actual result |

## Observations

- Feature extraction preserves the pre-trained BERT representations.
- Fine-tuning allows the model to adapt its representations to the sentiment classification task.
- Training from scratch starts without learned pre-trained weights.
- Training time and accuracy depend on the hardware, dataset, learning rate and number of epochs.

## Conclusion

Transfer learning helps reuse knowledge from pre-trained models. Fine-tuning adapts that knowledge to a specific task, while feature extraction keeps the base model frozen. Training from scratch requires the model to learn useful representations from the available training data.

:::7. Performance comparison guide
docs/performance_comparison.md create చేయి:
:::writing{variant="document" id="76002"}

# BERT Performance Comparison

## Experimental Setup

- Model: BERT Tiny
- Dataset: Rotten Tomatoes
- Training samples: 800
- Testing samples: 200
- Epochs: 2
- Batch size: 8
- Maximum sequence length: 128

## Results

Copy the actual measurements from `outputs/performance_comparison.csv`.

| Approach                      | Training Time | Test Accuracy |
| ----------------------------- | ------------- | ------------- |
| Pretrained Feature Extraction | Pending       | Pending       |
| Fine-tuned BERT               | Pending       | Pending       |
| BERT From Scratch             | Pending       | Pending       |

## Analysis

### Pretrained Feature Extraction

The BERT base layers remain frozen. The classifier learns to use the existing representations.

### Fine-tuned BERT

The entire model can update its weights to learn task-specific patterns.

### BERT From Scratch

The model begins with random weights and must learn representations from the training dataset.

## Limitations

This is a small educational experiment using a subset of the dataset and a compact BERT architecture. Results should not be treated as a benchmark for full-size BERT models.

The experiment does not establish that fine-tuning will always outperform every other approach. Performance depends on the dataset, training configuration and evaluation setup.
