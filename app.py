import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from wordcloud import WordCloud

MODEL_FILE = "model.pkl"
METRICS_FILE = "metrics.json"
DATA_FILE = "dataset.csv"

st.set_page_config(page_title="Fake Review Detection")

st.title("🕵️‍♀️ Fake Review Detection System")
st.write("Enter a review below to check if it's FAKE or REAL.")


# ---------- LOADERS ----------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):
        st.error("Model file not found. Please run train.py first.")
        return None, None
    model, vectorizer = joblib.load(MODEL_FILE)
    return model, vectorizer


@st.cache_data
def load_metrics():
    if not os.path.exists(METRICS_FILE):
        return None
    with open(METRICS_FILE, "r") as f:
        return json.load(f)


@st.cache_data
def load_dataset():
    if not os.path.exists(DATA_FILE):
        return None
    return pd.read_csv(DATA_FILE)


model, vectorizer = load_model()
if model is None or vectorizer is None:
    st.stop()

metrics = load_metrics()
df = load_dataset()

# ---------- INPUT + PREDICTION ----------
review = st.text_area("Enter review text here:", height=150)

if st.button("Predict"):
    if review.strip() == "":
        st.warning("Please enter a review first.")
    else:
        X = vectorizer.transform([review])

        proba = model.predict_proba(X)[0]  # [P(real), P(fake)]
        pred = model.predict(X)[0]         # 0 or 1

        label = "FAKE" if pred == 1 else "REAL"

        st.subheader(f"Prediction: {label}")

        st.subheader("Probabilities")
        st.write({
            "REAL": float(proba[0]),
            "FAKE": float(proba[1])
        })

        # Simple explanation text
        if label == "FAKE":
            st.info(
                "This review looks **FAKE**. The model detected patterns of "
                "overly promotional or incentive-based language."
            )
        else:
            st.info(
                "This review looks **REAL**. The model found language similar to "
                "genuine user experiences in the training data."
            )

# ---------- METRICS DISPLAY ----------
st.markdown("---")
st.subheader("📊 Model Metrics")

if metrics is None:
    st.info("Metrics file not found. Run train.py to generate metrics.")
else:
    train_acc = metrics.get("train_accuracy", None)
    test_acc = metrics.get("test_accuracy", None)
    cm_train = metrics.get("confusion_matrix_train", None)
    cm_test = metrics.get("confusion_matrix_test", None)
    n_samples = metrics.get("n_samples", None)
    n_train = metrics.get("n_train", None)
    n_test = metrics.get("n_test", None)

    col1, col2, col3 = st.columns(3)
    with col1:
        if n_samples is not None:
            st.metric("Total samples", n_samples)
    with col2:
        if n_train is not None:
            st.metric("Train samples", n_train)
    with col3:
        if n_test is not None:
            st.metric("Test samples", n_test)

    if train_acc is not None and test_acc is not None:
        st.write(f"**Train accuracy:** {train_acc:.3f}")
        st.write(f"**Test accuracy  :** {test_acc:.3f}")

    if cm_train is not None and cm_test is not None:
        st.write("Confusion Matrix – Train")
        df_cm_train = pd.DataFrame(
            np.array(cm_train),
            index=["REAL (0)", "FAKE (1)"],
            columns=["Pred REAL (0)", "Pred FAKE (1)"],
        )
        st.dataframe(df_cm_train)

        st.write("Confusion Matrix – Test")
        df_cm_test = pd.DataFrame(
            np.array(cm_test),
            index=["REAL (0)", "FAKE (1)"],
            columns=["Pred REAL (0)", "Pred FAKE (1)"],
        )
        st.dataframe(df_cm_test)

# ---------- WORD CLOUDS ----------
st.markdown("---")
st.subheader("☁️ Word Clouds (REAL vs FAKE Reviews)")

if df is None:
    st.info("dataset.csv not found, cannot generate word clouds.")
else:
    real_text = " ".join(df[df["label"] == "real"]["review"].astype(str).tolist())
    fake_text = " ".join(df[df["label"] == "fake"]["review"].astype(str).tolist())

    col1, col2 = st.columns(2)

    with col1:
        st.write("REAL reviews")
        if real_text.strip():
            wc_real = WordCloud(
                width=800, height=400, background_color="white"
            ).generate(real_text)
            plt.imshow(wc_real, interpolation="bilinear")
            plt.axis("off")
            st.pyplot(plt.gcf())
            plt.clf()
        else:
            st.write("No REAL reviews to display.")

    with col2:
        st.write("FAKE reviews")
        if fake_text.strip():
            wc_fake = WordCloud(
                width=800, height=400, background_color="white"
            ).generate(fake_text)
            plt.imshow(wc_fake, interpolation="bilinear")
            plt.axis("off")
            st.pyplot(plt.gcf())
            plt.clf()
        else:
            st.write("No FAKE reviews to display.")
