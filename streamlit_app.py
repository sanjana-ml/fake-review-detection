import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# -----------------------------
# CONFIG
# -----------------------------
TEXT_COL = "text_"
LABEL_COL = "label"   # ✅ FIXED

plt.rcParams["figure.figsize"] = (4, 3)
plt.rcParams["font.size"] = 9

st.set_page_config(page_title="Fake Review Detection", layout="wide")
st.title("Fake Review Detection System")

# -----------------------------
# CLEAN TEXT
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# -----------------------------
# LOAD DATA
# -----------------------------
raw_df = pd.read_csv("dataset/reviews.csv")

# -----------------------------
# PREPARE DATA
# -----------------------------
@st.cache_data
def prepare_data(df):
    df_clean = df.dropna().drop_duplicates().copy()

    df_model = df_clean[[TEXT_COL, LABEL_COL]].copy()

    # ✅ CORRECT LABEL CONVERSION
    df_model[LABEL_COL] = df_model[LABEL_COL].apply(
        lambda x: 1 if x == "OR" else 0
    )

    # Clean text
    df_model[TEXT_COL] = df_model[TEXT_COL].astype(str).apply(clean_text)

    return df_clean, df_model

# -----------------------------
# TRAIN MODELS
# -----------------------------
@st.cache_resource
def train_models(df_model):
    X = df_model[TEXT_COL]
    y = df_model[LABEL_COL]

    vectorizer = TfidfVectorizer(stop_words="english")
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    # Logistic Regression
    lr = LogisticRegression(max_iter=200)
    lr.fit(X_train, y_train)
    pred_lr = lr.predict(X_test)

    # Naive Bayes
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    pred_nb = nb.predict(X_test)

    return vectorizer, lr, nb, y_test, pred_lr, pred_nb

df_clean, df_model = prepare_data(raw_df)
vectorizer, model_lr, model_nb, y_test, pred_lr, pred_nb = train_models(df_model)

# -----------------------------
# MODEL SELECTION
# -----------------------------
acc_lr = accuracy_score(y_test, pred_lr)
acc_nb = accuracy_score(y_test, pred_nb)

best_model = model_lr if acc_lr >= acc_nb else model_nb
best_name = "Logistic Regression" if acc_lr >= acc_nb else "Naive Bayes"

# -----------------------------
# INPUT
# -----------------------------
review_input = st.text_area("Enter a Review")

if st.button("Predict"):

    st.markdown("---")

    # =========================
    # STEP 1: CLEANING
    # =========================
    st.header("Step 1: Data Cleaning")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Before Cleaning")
        st.write(raw_df.isnull().sum())
        st.write(f"Duplicates: {raw_df.duplicated().sum()}")

    with col2:
        st.subheader("After Cleaning")
        st.write(df_clean.isnull().sum())
        st.write(f"Duplicates: {df_clean.duplicated().sum()}")

    st.success("Dataset cleaned successfully.")

    st.markdown("---")

    # =========================
    # STEP 2: EDA
    # =========================
    st.header("Step 2: Exploratory Data Analysis")

    counts = df_model[LABEL_COL].value_counts()
    percentages = (counts / counts.sum()) * 100

    fig1, ax1 = plt.subplots(figsize=(4, 3))
    bars = ax1.bar(["Fake", "Real"], counts, color=["red", "green"])

    for i, bar in enumerate(bars):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height(),
                 f"{percentages.iloc[i]:.1f}%",
                 ha='center', fontsize=8)

    ax1.set_title("Dataset Distribution")
    st.pyplot(fig1, use_container_width=False)

    st.markdown("---")

    # =========================
    # STEP 3: MODEL COMPARISON
    # =========================
    st.header("Step 3: Model Comparison")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Logistic Regression Accuracy:", round(acc_lr, 3))
        st.write("Naive Bayes Accuracy:", round(acc_nb, 3))

    with col2:
        fig2, ax2 = plt.subplots(figsize=(4, 3))
        ax2.bar(["LR", "NB"], [acc_lr, acc_nb], color=["green", "orange"])
        ax2.set_title("Accuracy Comparison")
        st.pyplot(fig2, use_container_width=False)

    st.success(f"Best Model Selected: {best_name}")

    st.markdown("---")

    # =========================
    # STEP 4: PREDICTION
    # =========================
    st.header("Step 4: Prediction")

    clean_input = clean_text(review_input)
    input_vec = vectorizer.transform([clean_input])

    prediction = best_model.predict(input_vec)[0]
    probs = best_model.predict_proba(input_vec)[0]

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.success(f"Real Review ({probs[1]*100:.1f}%)")
        else:
            st.error(f"Fake Review ({probs[0]*100:.1f}%)")

    with col2:
        fig3, ax3 = plt.subplots(figsize=(4, 3))
        bars = ax3.bar(["Fake", "Real"], probs, color=["red", "green"])

        for i, bar in enumerate(bars):
            ax3.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height(),
                     f"{probs[i]*100:.1f}%",
                     ha='center', fontsize=8)

        ax3.set_title("Prediction Confidence")
        st.pyplot(fig3, use_container_width=False)

    st.markdown("---")

    # =========================
    # STEP 5: EXPLANATION
    # =========================
    st.header("Step 5: Explanation")

    feature_names = vectorizer.get_feature_names_out()
    vec_array = input_vec.toarray()[0]

    top_indices = vec_array.argsort()[-10:][::-1]
    important_words = [feature_names[i] for i in top_indices if vec_array[i] > 0]

    st.write("Important Words:", important_words)

    if prediction == 0:
        st.error("Reason: Review shows repetitive or generated patterns.")
    else:
        st.success("Reason: Review appears natural and human-written.")