# IMDB Sentiment Analysis – Assignment 2
## Improved Deep Learning Models

Building on the MLP baseline from Assignment 1, this repository contains three improved deep learning models for IMDB sentiment classification.

## Models
- **Model 1** – Bidirectional LSTM
- **Model 2** – Bidirectional GRU + Word2Vec embeddings (Gensim)
- **Model 3** – Multi-Kernel 1D TextCNN + Hyperparameter Tuning

## Evaluation Metrics
The following metrics were used to evaluate each model:

- **Accuracy** – the primary metric covered in class, measures the percentage of correct predictions
- **ROC-AUC (Area Under the ROC Curve)** – this metric was not covered in class, but I decided to include it based on further independent reading. After researching evaluation methods used in NLP literature, I found that ROC-AUC provides a more complete picture of model quality by measuring how well the model separates positive from negative reviews across all possible decision thresholds, not just at 0.5. It is a standard metric in sentiment analysis research papers. A score of 1.0 is perfect and 0.5 is random guessing — our models achieved between 0.926 and 0.950, indicating strong classification performance.

## Results Summary


| Model | Test Accuracy | ROC-AUC | Key Technique |
|-------|-------------|---------|--------------|
| Assignment 1 MLP (baseline) | ~70-75% | - | VADER + TextBlob features |
| Model 1 – Bidirectional LSTM | 85.46% | 92.62% | Learned embeddings + stacked BiLSTMs |
| Model 2 – GRU + Word2Vec | 87.75% | 94.62% | Pretrained Word2Vec embeddings (Gensim) |
| Model 3 – 1D TextCNN | 87.82% | 94.98% | Multi-kernel convolutions + hyperparameter tuning |

## Key Findings
- All 3 models significantly outperform the Assignment 1 MLP baseline
- The 1D TextCNN achieved the best accuracy (87.82%) while being the fastest to train (~6 min vs ~45 min for GRU)
- GRU + Word2Vec benefited from semantically rich pretrained embeddings
- The BiLSTM captured long-range dependencies but was slower on CPU

## How to Run
Open each notebook in VS Code and click **Run All**.

## Requirements
```bash
pip install tensorflow gensim scikit-learn matplotlib pandas numpy jupyter ipykernel
```
