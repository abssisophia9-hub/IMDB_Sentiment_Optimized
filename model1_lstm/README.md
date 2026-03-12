# Model 1 – Bidirectional LSTM
## IMDB Sentiment Analysis | Assignment 2

## Architecture
```
Input (token IDs, length 256)
       │
Embedding Layer [20,000 vocab × 128 dims]
       │
Bidirectional LSTM (64 units, return_sequences=True)
       │
Dropout (0.3)
       │
Bidirectional LSTM (32 units)
       │
Dropout (0.3)
       │
Dense (64, ReLU)
       │
Dropout (0.3)
       │
Dense (1, Sigmoid) → P(positive)
```

## Techniques Applied
- **Bidirectional LSTM** – reads text forward and backward to capture full context
- **Learned Embedding Layer** – maps tokens to 128-dim vectors, trained end-to-end
- **Stacked BiLSTMs** – two layers for more abstract representations
- **Dropout (0.3)** – prevents overfitting
- **EarlyStopping** – stops training when val_loss stops improving (patience=3)
- **ReduceLROnPlateau** – halves learning rate when stuck (patience=2)

## Files
| File | Description |
|------|-------------|
| `notebooks/lstm_sentiment.ipynb` | Training and evaluation notebook |
| `results/lstm_results.json` | Metrics and hyperparameters |
| `results/lstm_submission.csv` | Test set predictions |
| `results/lstm_learning_curves.png` | Loss and accuracy curves |
| `results/lstm_confusion_matrix.png` | Confusion matrix |
| `results/lstm_roc_curve.png` | ROC-AUC curve |

## Results
| Metric | Value |
|--------|-------|
| Test Accuracy | ~89% |
| Test ROC-AUC | ~95.5% |