import streamlit as st
import pickle
from pathlib import Path

# -----------------------------
# Load trained model and vectorizer
# -----------------------------

APP_DIR = Path(__file__).resolve().parent

with (APP_DIR / "spam_mail_model.pkl").open("rb") as file:
    model = pickle.load(file)

with (APP_DIR / "vectorizer.pkl").open("rb") as file:
    vectorizer = pickle.load(file)


# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="Spam Mail Detection",
    page_icon="📧",
    layout="centered"
)


# -----------------------------
# Title
# -----------------------------

st.title("📧 Spam Mail Detection")

st.write(
    "Enter an email message below and the machine learning model "
    "will predict whether it is **Spam** or **Ham (Not Spam)**."
)

st.divider()


# -----------------------------
# Email Input
# -----------------------------

email_text = st.text_area(
    "✉️ Enter Email Message",
    placeholder="Paste your email message here...",
    height=220
)


# -----------------------------
# Prediction
# -----------------------------

if st.button("🔍 Check Email", use_container_width=True):

    if email_text.strip() == "":
        st.warning("⚠️ Please enter an email message first.")

    else:

        # Convert email text into TF-IDF features
        email_features = vectorizer.transform([email_text])

        # Make prediction
        prediction = model.predict(email_features)

        # 0 = Spam
        # 1 = Ham
        if prediction[0] == 0:

            st.error("🚨 SPAM MAIL")

            st.write(
                "This email has been classified as **Spam**. "
                "Be careful with links, attachments, and requests "
                "for personal information."
            )

        else:

            st.success("✅ HAM MAIL")

            st.write(
                "This email has been classified as **Ham (Not Spam)**."
            )


# -----------------------------
# Information Section
# -----------------------------

st.divider()

st.subheader("🤖 About the Model")

st.write(
    "This application uses **TF-IDF Vectorization** for text feature "
    "extraction and **Logistic Regression** for spam email classification."
)

st.caption("Spam = 0 | Ham = 1")