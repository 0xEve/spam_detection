# Spam Detection

A small web app that checks whether a message is spam. Paste in an email or text, and it tells you spam or ham (not spam) with a confidence score.

Live demo: https://spam-detection-sigma-seven.vercel.app

## How it works

- Text is turned into numbers with a TF-IDF vectorizer (English stop words removed, top 3000 features).
- A Multinomial Naive Bayes classifier predicts the label.
- The model is trained on 80% of the data and scored on the other 20%. That test accuracy is shown on the page.
- The trained vectorizer and model are saved together in `spam_model.joblib`, so the server loads them at startup instead of retraining.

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
