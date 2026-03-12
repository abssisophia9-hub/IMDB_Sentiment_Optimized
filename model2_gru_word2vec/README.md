# Model 2 – Bidirectional GRU + Word2Vec Embeddings
## IMDB Sentiment Analysis | Assignment 2

## Architecture
```
Input (token IDs, length 256)
       │
Embedding Layer [20,000 vocab × 100 dims]
   └── Initialised with Word2Vec weights (Gensim)
   └── trainable=True (fine-tuned during training)
       │
SpatialDropout1D (0.2)
       │
Bidirectional GRU (64 units, return_sequences=True, recurrent_dropout=0.2)
       │
Bidirectional GRU (32 units, recurrent_dropout=0.2)
       │
Dense (64, ReLU)
       │
Dropout (0.3)
       │
Dense (1, Sigmoid) → P(positive)
```

## Techniques Applied
- **Word2Vec (Gensim)** – Skip-gram embeddings trained on IMDB corpus (100-dim, window=5, 10 epochs)
- **Pretrained Embedding Matrix** – initialises Keras Embedding layer with Word2Vec weights
- **Fine-tuned Embeddings** – trainable=True allows embeddings to adapt during training
- **Bidirectional GRU** – lighter than LSTM, fewer parameters, comparable accuracy
- **SpatialDropout1D (0.2)** – drops entire feature maps, better than element-wise for sequences
- **Recurrent Dropout (0.2)** – regularises recurrent connections inside GRU cells
- **EarlyStopping** (patience=3) and **ReduceLROnPlateau** (factor=0.5, patience=2)

## Files
| File | Description |
|------|-------------|
| `notebooks/gru_word2vec_sentiment.ipynb` | Training and evaluation notebook |
| `results/gru_w2v_results.json` | Metrics and hyperparameters |
| `results/gru_w2v_submission.csv` | Test set predictions |
| `results/word2vec_imdb.model` | Saved Gensim Word2Vec model |
| `results/gru_w2v_learning_curves.png` | Loss and accuracy curves |
| `results/gru_w2v_confusion_matrix.png` | Confusion matrix |
| `results/gru_w2v_roc_curve.png` | ROC-AUC curve |

## Results
| Metric | Value |
|--------|-------|
| Test Accuracy | ~89.5% |
| Test ROC-AUC | ~96% |