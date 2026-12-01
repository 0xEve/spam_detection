# Spam Detection

A small web app that checks whether a message is spam. Paste in an email or text, and it tells you spam or ham (not spam) with a confidence score.

Live demo: https://spam-detection-sigma-seven.vercel.app

## How it works

- Text is turned into numbers with a TF-IDF vectorizer (English stop words removed, top 3000 features).
- A Multinomial Naive Bayes classifier predicts the label.
- Duplicate messages are dropped, the data is split 80/20 first, and the vectorizer is fit on the training part only, so the test set stays unseen. That test accuracy is shown on the page.
- The trained vectorizer and model are saved together in `spam_model.joblib`, so the server loads them at startup instead of retraining.

## Results

Dataset: 5,171 emails (about 29% spam, Enron-style ham). 178 duplicate messages are removed, leaving 4,993. Scores are on a stratified 20% held-out test set (999 emails, `random_state=42`):

| Metric | Score |
| --- | --- |
| Accuracy | 94.69% |
| Precision | 86.59% |
| Recall | 96.93% |
| F1 | 91.47% |
| ROC-AUC | 0.986 |

![Model performance](docs/performance.png)

The dataset:

![Dataset overview](docs/dataset.jpg)

Words the model leans on most (note the ham side is full of Enron-specific words like `enron`, `hpl`, `ect`, so it will do worse on mail from other sources):

![Top signal words per class](docs/signal-words.png)

Recall is higher than precision: the model catches most spam but flags some normal emails too. A single split on one dataset, so treat the numbers as a baseline, not a guarantee on other mail. The exploration and plots are in the [Kaggle notebook](https://www.kaggle.com/code/abdelrhmanev/spam-detection-kaggle-notebook).

## Project structure

```
app.py             Flask app: web page and /predict endpoint
train_model.py     trains the model and saves spam_model.joblib
spam_model.joblib  trained vectorizer, model and accuracy
requirements.txt   dependencies
vercel.json        Vercel deployment config
```

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000.

## Retrain the model

Put a `spam.csv` next to `train_model.py` (label in the first column as `ham` or `spam`, message text in the second), then run:

```bash
python train_model.py
```

This overwrites `spam_model.joblib` and prints the new test accuracy.

## API

`POST /predict` with JSON `{"message": "your text"}`

```json
{"label": "spam", "confidence": 97.31}
```

An empty message returns a 400 with an error.

## Stack

Python, Flask, scikit-learn, pandas, joblib. Deployed on Vercel.
