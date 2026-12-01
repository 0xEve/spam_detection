import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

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

tfidf = TfidfVectorizer(stop_words="english", max_features=3000)
X = tfidf.fit_transform(df["message"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

accuracy = round(accuracy_score(y_test, model.predict(X_test)) * 100, 2)
print(f"Test accuracy: {accuracy}%")

joblib.dump({"tfidf": tfidf, "model": model, "accuracy": accuracy}, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")
