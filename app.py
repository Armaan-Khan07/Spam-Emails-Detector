"""
Spam Email Detector - Streamlit app
LSTM model (TensorFlow/Keras) that classifies an email as Spam or Ham.
"""

import json
import os
import pickle
import string

import numpy as np
import streamlit as st

# ----------------------------------------------------------------------------
# Config (must match the notebook)
# ----------------------------------------------------------------------------
MAX_LEN = 100
THRESHOLD = 0.5
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_model.keras")
TOKENIZER_PATH = os.path.join(BASE_DIR, "models", "tokenizer.pkl")
WORD_INDEX_PATH = os.path.join(BASE_DIR, "models", "word_index.json")
GITHUB_URL = "https://github.com/Armaan-Khan07/Spam-Emails-Detector"

st.set_page_config(page_title="Spam Email Detector", page_icon="📧", layout="centered")

st.markdown(
    """
    <style>
    .block-container {max-width: 780px; padding-top: 2.2rem;}
    .result-card {padding: 1.1rem 1.4rem; border-radius: 14px; margin: 1rem 0 0.6rem 0;
                  background: rgba(127,127,127,0.08); border: 1px solid rgba(127,127,127,0.25);}
    .result-card.spam {border-left: 6px solid #ef4444;}
    .result-card.ham  {border-left: 6px solid #22c55e;}
    .result-title {font-size: 1.5rem; font-weight: 700; margin: 0;}
    .muted {color: #9ca3af; font-size: 0.9rem; margin: 0.2rem 0 0 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Loading (cached so it runs only once)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    import nltk
    from nltk.corpus import stopwords
    from tensorflow.keras.models import load_model

    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        stop_words = set(stopwords.words("english"))

    model = load_model(MODEL_PATH, compile=False)

    # Prefer the plain-JSON vocabulary (most portable); fall back to the pickle.
    if os.path.exists(WORD_INDEX_PATH):
        with open(WORD_INDEX_PATH, "r", encoding="utf-8") as f:
            word_index = json.load(f)
    else:
        with open(TOKENIZER_PATH, "rb") as f:
            word_index = pickle.load(f).word_index

    return model, word_index, stop_words


# ----------------------------------------------------------------------------
# Preprocessing (identical to the notebook)
# ----------------------------------------------------------------------------
def clean_text(text, stop_words):
    text = text.replace("Subject", "")
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [w.lower() for w in text.split() if w.lower() not in stop_words]
    return " ".join(words)


def to_padded_sequence(cleaned, word_index):
    tokens = cleaned.split()
    ids = [word_index[w] for w in tokens if w in word_index]
    known, total = len(ids), len(tokens)
    ids = ids[:MAX_LEN]                              # truncating="post"
    ids = ids + [0] * (MAX_LEN - len(ids))           # padding="post"
    return np.array([ids], dtype="int32"), known, total


def predict(text, model, word_index, stop_words):
    cleaned = clean_text(text, stop_words)
    seq, known, total = to_padded_sequence(cleaned, word_index)
    prob = float(model.predict(seq, verbose=0)[0][0])
    return prob, cleaned, known, total


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
EXAMPLES = {
    "spam": (
        "Subject: cheap software, huge discount! Buy Windows and Office now. "
        "Limited offer, click here to claim your prize and save up to 90 percent. Act today!"
    ),
    "ham": (
        "Subject: meter reading for january. Hi team, please find attached the gas nomination "
        "for tomorrow. Let me know if the volumes need to change before the 10 am deadline."
    ),
}


def set_example(kind):
    st.session_state["email_text"] = EXAMPLES[kind]


def clear_text():
    st.session_state["email_text"] = ""


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title("📧 Spam Email Detector")
st.caption("An LSTM neural network (TensorFlow/Keras) that tells spam from legitimate email.")

missing = [p for p in (MODEL_PATH,) if not os.path.exists(p)]
if missing or not (os.path.exists(TOKENIZER_PATH) or os.path.exists(WORD_INDEX_PATH)):
    st.error(
        "Model files not found. Run the last cell of the notebook, which saves "
        "`models/spam_model.keras` and `models/tokenizer.pkl`, then push the `models/` folder to GitHub."
    )
    st.stop()

try:
    model, word_index, stop_words = load_artifacts()
except Exception as e:  # noqa: BLE001
    st.error(
        "The model could not be loaded. This usually means the TensorFlow/Keras version on this "
        "server differs from the one used for training."
    )
    st.exception(e)
    st.stop()

if "email_text" not in st.session_state:
    st.session_state["email_text"] = ""

c1, c2, c3 = st.columns(3)
c1.button("Try spam example", on_click=set_example, args=("spam",))
c2.button("Try ham example", on_click=set_example, args=("ham",))
c3.button("Clear", on_click=clear_text)

email_text = st.text_area(
    "Email content",
    key="email_text",
    height=220,
    placeholder="Paste the email subject and body here...",
)

if st.button("Check email", type="primary"):
    if len(email_text.strip()) < 15:
        st.warning("Please paste a longer email (at least a sentence) for a reliable result.")
    else:
        with st.spinner("Analyzing..."):
            prob, cleaned, known, total = predict(email_text, model, word_index, stop_words)

        if known == 0:
            st.warning("None of the words were recognized by the model, so the result is unreliable.")
        else:
            is_spam = prob >= THRESHOLD
            confidence = prob if is_spam else 1 - prob
            label = "Spam" if is_spam else "Not Spam (Ham)"
            css = "spam" if is_spam else "ham"
            icon = "🚨" if is_spam else "✅"

            st.markdown(
                f"""
                <div class="result-card {css}">
                    <p class="result-title">{icon} {label}</p>
                    <p class="muted">Confidence: {confidence * 100:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob, 0.0), 1.0), text=f"Spam probability: {prob * 100:.1f}%")

            if 0.35 <= prob <= 0.65:
                st.info("This is a borderline result. Treat it with care.")

            with st.expander("How the email was processed"):
                st.write(f"Words recognized by the model: **{known} of {total}** (after cleaning)")
                st.code(cleaned[:600] + ("..." if len(cleaned) > 600 else ""), language=None)

with st.expander("About this model"):
    st.markdown(
        """
        - **Architecture:** Embedding (32) → LSTM (16) → Dense (32) → Sigmoid
        - **Preprocessing:** remove punctuation, lowercase, remove English stopwords, pad to 100 tokens
        - **Training data:** class-balanced Enron-style spam/ham email dataset
        - **Test accuracy:** about 96-97%
        - Predictions are probabilistic, so a classifier like this can still make mistakes.
        """
    )

st.markdown(
    f"<p class='muted' style='text-align:center; margin-top:2rem;'>"
    f"Built by Armaan · <a href='{GITHUB_URL}' target='_blank'>GitHub</a></p>",
    unsafe_allow_html=True,
)
