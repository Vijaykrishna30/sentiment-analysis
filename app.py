import streamlit as st
from transformers import pipeline
import pandas as pd
import matplotlib.pyplot as plt
import json, os, hashlib

# ---------------------------
# Page configuration
# ---------------------------
st.set_page_config(
    page_title="Sentiment Prediction App",
    page_icon="🤖",
    layout="centered"
)

# ---------------------------
# Authentication Helpers
# ---------------------------
USERS_FILE = "users.json"

def hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode("utf-8")).hexdigest()

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    return {"admin": hash_pw("1234")}  # default admin user

def save_users(users: dict):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

if "users" not in st.session_state:
    st.session_state.users = load_users()
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""

def rerun():
    st.rerun()


# ---------------------------
# Cache model load
# ---------------------------
@st.cache_resource
def load_model():
    MODEL_PATH = r"C:\Users\Dell\Downloads\sentiment mowa\checkpoint-9500"
    return pipeline("text-classification", model=MODEL_PATH, tokenizer=MODEL_PATH)

classifier = load_model()

# ---------------------------
# Label mapping
# ---------------------------
label_mapping = {
    "happiness": "positive",
    "love": "positive",
    "surprise": "positive",
    "desire": "positive",
    "sadness": "negative",
    "anger": "negative",
    "fear": "negative",
    "disgust": "negative",
    "shame": "negative",
    "guilt": "negative",
    "sarcasm": "negative",
    "neutral": "neutral",
    "confusion": "neutral"
}

emoji_map = {
    "positive": "😊",
    "negative": "😞",
    "neutral": "😐",
    "Unknown": "❓"
}

# ---------------------------
# Backgrounds
# ---------------------------
# ---------------------------
# Background (Single Lite Dark Image)
# ---------------------------
bg_url = "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=1600&q=80"
  # lite-dark style image

page_bg = f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-image: url("{bg_url}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}
h1, h2, h3, h4, p, label, .stMarkdown, .stButton>button {{
    color: #ffffff !important;
    text-shadow: 1px 1px 2px #000000;
}}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)


# ---------------------------
# Login / Signup Page
# ---------------------------
if not st.session_state.logged_in:
    st.title("🔐 Login / Sign Up")

    mode = st.radio("Choose Action", ["Login", "Sign Up"], horizontal=True)

    username = st.text_input("👤 Username").strip()
    password = st.text_input("🔑 Password", type="password")

    if mode == "Login":
        if st.button("Login", use_container_width=True):
            if (
                username in st.session_state.users
                and hash_pw(password) == st.session_state.users[username]
            ):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.success(f"✅ Welcome back {username}!")
                rerun()
            else:
                st.error("❌ Invalid username or password")

    else:  # Sign Up
        if st.button("Create Account", use_container_width=True):
            if not username or not password:
                st.warning("⚠️ Username and password cannot be empty")
            elif username in st.session_state.users:
                st.error("⚠️ Username already exists")
            else:
                st.session_state.users[username] = hash_pw(password)
                save_users(st.session_state.users)
                st.success("🎉 Account created! Please login now.")

else:
    # ---------------------------
    # Main App (after login)
    # ---------------------------
    st.sidebar.success(f"👋 Hello, {st.session_state.username}")
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.username = ""
        rerun()

    st.title("📝 Sentiment Prediction with BERT")
    st.markdown("<p style='color:white'>Type a sentence below to analyze its sentiment.</p>", unsafe_allow_html=True)

    user_input = st.text_area("💬 Your text here:")

    if st.button("🔍 Predict Sentiment"):
        if user_input.strip():
            result = classifier(user_input, top_k=None)
            if isinstance(result, list) and len(result) > 0:
                df = pd.DataFrame(result)
                df["mapped"] = df["label"].str.lower().map(label_mapping).fillna("Unknown")

                # Top prediction
                top_pred = df.iloc[df["score"].idxmax()]
                final_sentiment = top_pred["mapped"]
                score = top_pred["score"]

                # Save background state for refresh
                st.session_state.bg = final_sentiment

                # Show result
                st.subheader("🔮 Prediction Result")
                st.markdown(
                    f"""
                    *Predicted Label:* {top_pred['label']}  
                    *Mapped Sentiment:* {emoji_map.get(final_sentiment, '❓')} *{final_sentiment.capitalize()}*  
                    *Confidence Score:* {score:.2f}
                    """
                )

                # Confidence distribution
                st.subheader("📊 Confidence Distribution (Grouped)")
                sentiment_distribution = df.groupby("mapped")["score"].sum()

                for sentiment in ["positive", "negative", "neutral"]:
                    if sentiment not in sentiment_distribution:
                        sentiment_distribution[sentiment] = 0

                sentiment_df = sentiment_distribution.reset_index()
                sentiment_df.columns = ["Sentiment", "Score"]

                st.bar_chart(sentiment_df.set_index("Sentiment"))

                # Pie chart
                st.subheader("📈 Sentiment Mapping Distribution")
                fig, ax = plt.subplots()
                ax.pie(
                    sentiment_distribution,
                    labels=sentiment_distribution.index,
                    autopct="%1.1f%%",
                    colors=["#4CAF50", "#FF5252", "#FFC107"],
                    startangle=140,
                    wedgeprops={"edgecolor": "black"}
                )
                ax.axis("equal")
                st.pyplot(fig)

            else:
                st.error("⚠ No prediction result found.")
        else:
            st.warning("⚠ Please enter some text for prediction.")
