import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import json

DATA_FILE = "dataset.csv"
MODEL_FILE = "model.pkl"
METRICS_FILE = "metrics.json"

# ---------- LOAD DATA ----------
df = pd.read_csv(DATA_FILE)

X = df["review"]
y = df["label"].map({"real": 0, "fake": 1})  # 0 = REAL, 1 = FAKE

# ---------- VECTORIZATION ----------
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# ---------- TRAIN / TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- TRAIN MODEL ----------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------- EVALUATE ----------
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

cm_train = confusion_matrix(y_train, y_train_pred).tolist()
cm_test = confusion_matrix(y_test, y_test_pred).tolist()

# ---------- SAVE MODEL & VECTORIZER ----------
joblib.dump((model, vectorizer), MODEL_FILE)

# ---------- SAVE METRICS ----------
metrics = {
    "train_accuracy": float(train_accuracy),
    "test_accuracy": float(test_accuracy),
    "confusion_matrix_train": cm_train,
    "confusion_matrix_test": cm_test,
    "n_samples": int(len(df)),
    "n_train": int(len(y_train)),
    "n_test": int(len(y_test)),
}

with open(METRICS_FILE, "w") as f:
    json.dump(metrics, f)

print("Training completed.")
print(f"Train accuracy: {train_accuracy:.3f}")
print(f"Test  accuracy: {test_accuracy:.3f}")
print("Train confusion matrix:", cm_train)
print("Test  confusion matrix:", cm_test)
