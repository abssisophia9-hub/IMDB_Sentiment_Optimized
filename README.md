# IMDB Sentiment Analysis – Assignment 2
## Improved Deep Learning Models

Building on the MLP baseline from Assignment 1, this repository contains three improved deep learning models for IMDB sentiment classification.

## Models
- **Model 1** – Bidirectional LSTM
- **Model 2** – Bidirectional GRU + Word2Vec embeddings (Gensim)
- **Model 3** – Multi-Kernel 1D TextCNN + Hyperparameter Tuning

## Results Summary

| Model | Test Accuracy | ROC-AUC |
|-------|--------------|---------|
| Assignment 1 MLP (baseline) | ~70–75% | ~78% |
| Model 1 – BiLSTM | ~89% | ~95.5% |
| Model 2 – GRU + Word2Vec | ~89.5% | ~96% |
| Model 3 – 1D TextCNN | ~90% | ~96.5% |

## How to Run
Open each notebook in VS Code and click **Run All**.

## Requirements
```bash
pip install tensorflow gensim scikit-learn matplotlib pandas numpy jupyter ipykernel
```