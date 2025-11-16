# Fake Review Detection System 🕵️‍♀️

A machine learning project that detects whether a product review is **FAKE** or **REAL** using a Logistic Regression model and a Streamlit web app.

## 🔧 Tech Stack

- **Python**
- **scikit-learn**
- **pandas**
- **Streamlit**
- **TfidfVectorizer** for text features
- **Logistic Regression** classifier

## 📁 Project Structure

```text
.
├── app.py               # Streamlit app (UI + prediction + metrics + word clouds)
├── train.py             # Trains the model on dataset.csv and saves model + metrics
├── make_dataset.py      # Generates a synthetic dataset of fake/real reviews
├── dataset.csv          # Generated dataset (1000 reviews: 50% REAL, 50% FAKE)
├── model.pkl            # Saved Logistic Regression model + TF-IDF vectorizer
├── metrics.json         # Saved train/test accuracy + confusion matrices
├── requirements.txt     # Python dependencies
└── README.md
