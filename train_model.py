import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "spam.csv")
MODEL_PATH = os.path.join(BASE_DIR, "spam_model.joblib")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"spam.csv not found, put it next to this script: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, encoding="latin-1")
df = df.iloc[:, :2]
df.columns = ["label", "message"]
df = df.dropna(subset=["label", "message"])

df["label"] = df["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)
df = df.drop_duplicates(subset="message")

X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

tfidf = TfidfVectorizer(stop_words="english", max_features=3000)
train_vectors = tfidf.fit_transform(X_train)
test_vectors = tfidf.transform(X_test)

model = MultinomialNB()
model.fit(train_vectors, y_train)

pred = model.predict(test_vectors)
accuracy = round(accuracy_score(y_test, pred) * 100, 2)
print(f"Test accuracy: {accuracy}%")
print(f"Precision: {precision_score(y_test, pred) * 100:.2f}%")
print(f"Recall: {recall_score(y_test, pred) * 100:.2f}%")
print(f"F1: {f1_score(y_test, pred) * 100:.2f}%")
print(f"ROC-AUC: {roc_auc_score(y_test, model.predict_proba(test_vectors)[:, 1]):.3f}")

joblib.dump({"tfidf": tfidf, "model": model, "accuracy": accuracy}, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
