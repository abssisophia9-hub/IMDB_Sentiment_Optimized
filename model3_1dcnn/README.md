# Model 3 – Multi-Kernel 1D TextCNN
## IMDB Sentiment Analysis | Assignment 2

## Architecture
```
Input (token IDs, length 300)
       │
Embedding Layer [20,000 vocab × 128 dims]
       │
Dropout (0.2)
       │
┌─────────────────────────────────────────┐
│ 4 Parallel Convolutional Branches       │
│                                         │
│  Conv1D(128 filters, kernel=2, ReLU)    │
│      → GlobalMaxPool1D                  │
│                                         │
│  Conv1D(128 filters, kernel=3, ReLU)    │
│      → GlobalMaxPool1D                  │
│                                         │
│  Conv1D(128 filters, kernel=4, ReLU)    │
│      → GlobalMaxPool1D                  │
│                                         │
│  Conv1D(128 filters, kernel=5, ReLU)    │
│      → GlobalMaxPool1D                  │
└─────────────────────────────────────────┘
       │
Concatenate [4 × 128 = 512 features]
       │
BatchNormalization
       │
Dropout (0.5)
       │
Dense (128, ReLU) + L2 regularisation
       │
Dropout (0.5)
       │
Dense (1, Sigmoid) → P(positive)
```

## Techniques Applied
- **Multi-Kernel TextCNN** – parallel Conv1D branches detect bigrams, trigrams, 4-grams, 5-grams simultaneously
- **GlobalMaxPooling** – picks the strongest signal per filter across the whole sequence
- **Hyperparameter Tuning** – manual grid search over filter sizes, num_filters, and learning rate
- **BatchNormalization** – stabilises activations after concatenation
- **L2 Regularisation (1e-4)** – penalises large weights in Conv and Dense layers
- **Dropout (0.5)** – heavy dropout on the large concatenated feature vector
- **EarlyStopping** (patience=3) and **ReduceLROnPlateau** (factor=0.5, patience=2)

## Hyperparameter Tuning Grid
| filter_sizes | num_filters | learning_rate |
|-------------|-------------|---------------|
| (3,4,5) | 64 | 1e-3 |
| (2,3,4,5) | 128 | 1e-3 |
| (2,3,4,5) | 128 | 5e-4 |

## Files
| File | Description |
|------|-------------|
| `notebooks/cnn_sentiment.ipynb` | Training, tuning and evaluation notebook |
| `results/cnn_results.json` | Metrics, tuning table, hyperparameters |
| `results/cnn_submission.csv` | Test set predictions |
| `results/cnn_learning_curves.png` | Loss and accuracy curves |
| `results/cnn_confusion_matrix.png` | Confusion matrix |
| `results/cnn_roc_curve.png` | ROC-AUC curve |

## Results
| Metric | Value |
|--------|-------|
| Test Accuracy | ~90% |
| Test ROC-AUC | ~96.5% |