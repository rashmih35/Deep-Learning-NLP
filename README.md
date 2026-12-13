# Deep-Learning-NLP
# Toxic Comment Detection and Detoxification

A two-phase deep learning project that finds toxic comments and rewrites them in more neutral language.

- **Phase One:** multi-label toxicity classification, comparing a BiLSTM baseline with a fine-tuned RoBERTa model.
- **Phase Two:** a T5 model that rewrites toxic text, combined with the RoBERTa classifier in a Gradio app.

> **Content warning:** the datasets, and some notebook outputs, contain offensive language.

## Pipeline

```
input comment ──► RoBERTa classifier ──► toxic? ── no ──► return unchanged
                                            │
                                           yes
                                            ▼
                                   T5 detoxifier ──► rewritten comment
```

## Repository structure

| Notebook | What it does |
|---|---|
| `PhaseOne_LSTM.ipynb` | Data exploration, text cleaning, BiLSTM baseline |
| `PhaseOne_ROBERTa.ipynb` | Fine-tunes `roberta-base` for six toxicity labels |
| `PhaseTwo_T5.ipynb` | Fine-tunes `t5-base` for detoxification and evaluates it |
| `PhaseTwo_Model_Integration.ipynb` | Joins classifier and detoxifier, with a Gradio UI |

## Datasets

**Classification:** the [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) data (`train.csv`, `test.csv`, `test_labels.csv`).

- 159,571 training comments
- 63,978 scored test comments (rows labelled `-1` are removed)
- Six labels, heavily imbalanced:

| Label | Share of training comments |
|---|---|
| toxic | 9.58% |
| obscene | 5.29% |
| insult | 4.94% |
| severe_toxic | 1.00% |
| identity_hate | 0.88% |
| threat | 0.30% |

**Detoxification:** [`s-nlp/paradetox`](https://huggingface.co/datasets/s-nlp/paradetox), 19,744 toxic and neutral sentence pairs, split 90/10 into training and validation. It is downloaded automatically.

## Models

### BiLSTM baseline

- Cleaning, stop-word removal and lemmatisation (NLTK)
- Sequences padded to 200 tokens, vocabulary of 158,584 words
- Embedding (128) → Bidirectional LSTM (128) → Dense (6, sigmoid)
- Adam, binary cross-entropy, batch size 32, 5 epochs

### RoBERTa classifier

- `roberta-base`, maximum length 64 tokens
- Adam (learning rate 2e-5), batch size 128, mixed precision
- 90/10 train/validation split
- Early stopping on validation loss (stopped after epoch 4, best was epoch 3)

### T5 detoxifier

- `t5-base`, input prefix `detoxify: `, maximum length 64 tokens
- AdamW (learning rate 2e-4), linear warmup, batch size 8, 4 epochs
- The checkpoint with the lowest validation loss is kept (epoch 2, loss 0.8078)

## Results

### RoBERTa

| Split | Loss | Mean ROC-AUC |
|---|---|---|
| Validation (15,958) | 0.0402 | 0.9828 |
| Test (63,978) | 0.0733 | 0.9703 |

Per label, on the validation split at threshold 0.5:

| Label | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| toxic | 0.984 | 0.82 | 0.82 | 0.82 |
| severe_toxic | 0.992 | 0.46 | 0.26 | 0.33 |
| obscene | 0.989 | 0.83 | 0.79 | 0.81 |
| threat | 0.994 | 0.44 | 0.68 | 0.53 |
| insult | 0.988 | 0.76 | 0.77 | 0.76 |
| identity_hate | 0.983 | 0.61 | 0.50 | 0.55 |

### BiLSTM

On the test set at threshold 0.5:

| Label | Precision | Recall | F1 |
|---|---|---|---|
| toxic | 0.51 | 0.86 | 0.64 |
| severe_toxic | 0.39 | 0.39 | 0.39 |
| obscene | 0.59 | 0.78 | 0.67 |
| threat | 0.43 | 0.34 | 0.38 |
| insult | 0.63 | 0.63 | 0.63 |
| identity_hate | 0.67 | 0.40 | 0.50 |
| **micro avg** | 0.55 | 0.74 | 0.64 |

The two per-label tables use different splits (RoBERTa: validation, BiLSTM: test), so they are not a direct comparison.

### T5 detoxification

Measured on 100 validation samples:

| Metric | Measured with | Score |
|---|---|---|
| Outputs classified as neutral | `s-nlp/roberta_toxicity_classifier` | 93.00% |
| Content preservation (higher is better) | BERTScore F1 against the input | 0.9537 |
| Grammatical acceptability (higher is better) | BERT fine-tuned on CoLA | 73.00% |
| Perplexity (lower is better) | GPT-2 | 348.91 |

## Getting started

The notebooks were written for **Google Colab** with a GPU and Google Drive.

```bash
pip install "tensorflow==2.19.*" "tf-keras==2.19.*" "transformers==4.57.3" torch \
    datasets evaluate bert-score nltk scikit-learn pandas numpy matplotlib \
    wordcloud tqdm sentencepiece "gradio==5.50.0"
```

1. Download the Jigsaw CSV files into `MyDrive/DeepLearning_Dataset/`.
2. Run `PhaseOne_LSTM.ipynb` (optional baseline).
3. Run `PhaseOne_ROBERTa.ipynb`. It saves the classifier to `MyDrive/DeepLearningGroup5/roberta_toxic`.
4. Run `PhaseTwo_T5.ipynb`. It saves the detoxifier to `MyDrive/Colab Notebooks/DeepLearningGroup5/Pipeline_Models/best_detox_model`.
5. In `PhaseTwo_Model_Integration.ipynb`, set `ROBERTA_PATH` and `T5_PATH` to those two folders, then run it to launch the Gradio app.

Trained model weights are not included in this repository.

## Known issues

**Integration**
- `T5_PATH` does not match the folder the T5 notebook saves to (`Colab Notebooks/` is missing).
- The saved run failed to load the RoBERTa model, so it does not show a working end-to-end result.
- The pipeline applies `softmax` to the classifier's logits. The model is multi-label, so it should use `tf.sigmoid`. As written, clearly harmless text can receive a high toxicity score.

**BiLSTM**
- The cleaning patterns are written as regular expressions but applied with `str.replace`, so the regex ones never match. `re.sub` is needed.
- The training and validation sets are reshuffled each epoch before being split, so they overlap. Validation scores are optimistic; rely on the test results.
- The inference helpers skip the first cleaning step used in training.

**T5**
- The final two cells of the saved notebook end in errors (an undefined function and a wrong local model path).
- The evaluation uses the same validation set that selected the checkpoint, and only 100 samples of it.
