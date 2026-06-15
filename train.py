import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Create models folder
os.makedirs("models", exist_ok=True)

# Load data
df = pd.read_csv("dataset/reviews.csv")

TEXT_COL = "text_"
LABEL_COL = "rating"

# Cleaning
# Cleaning
df = df[[TEXT_COL, LABEL_COL]].dropna().drop_duplicates()

# Convert rating → binary (IMPORTANT FIX)
df[LABEL_COL] = df[LABEL_COL].apply(lambda x: 1 if x >= 4 else 0)

X = df[TEXT_COL]
y = df[LABEL_COL]
# Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X_vec = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# -------------------------------
# MODEL 1: Logistic Regression
# -------------------------------
lr = LogisticRegression(max_iter=200)
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

# -------------------------------
# MODEL 2: Naive Bayes
# -------------------------------
nb = MultinomialNB()
nb.fit(X_train, y_train)
pred_nb = nb.predict(X_test)

# -------------------------------
# METRICS FUNCTION
# -------------------------------
def evaluate_model(name, y_test, pred):
    print(f"\n===== {name} =====")
    print("Accuracy :", accuracy_score(y_test, pred))
    print("Precision:", precision_score(y_test, pred))
    print("Recall   :", recall_score(y_test, pred))
    print("F1 Score :", f1_score(y_test, pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

# Evaluate both
evaluate_model("Logistic Regression", y_test, pred_lr)
evaluate_model("Naive Bayes", y_test, pred_nb)

# -------------------------------
# MODEL SELECTION
# -------------------------------
acc_lr = accuracy_score(y_test, pred_lr)
acc_nb = accuracy_score(y_test, pred_nb)

best_model = lr if acc_lr > acc_nb else nb
model_name = "Logistic Regression" if acc_lr > acc_nb else "Naive Bayes"

print(f"\n✅ BEST MODEL SELECTED: {model_name}")

# Save
pickle.dump(best_model, open("models/model.pkl", "wb"))
pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))