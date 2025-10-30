import streamlit as st
import joblib
import re, nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources (only needed first run)
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# Load model + vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Preprocessing
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    # Use a simple tokenizer to avoid NLTK punkt errors
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t.isalpha() and t not in stop_words]
    return " ".join(tokens)

def predict_sentiment(review):
    processed = preprocess_text(review)
    vec = vectorizer.transform([processed])
    pred = model.predict(vec)[0]
    # Get confidence score using decision_function (for LinearSVC)
    try:
        decision = model.decision_function(vec)
        if len(decision.shape) == 1:
            # Binary classification fallback
            confidence = abs(decision[0])
        else:
            # Multiclass: take max probability for predicted class
            confidence = max(decision[0])
    except Exception:
        confidence = None
    label_map = {0: "Negative 😡", 1: "Positive 😀", 2: "Neutral 😐"}
    sentiment = label_map.get(pred, str(pred))
    return sentiment, confidence

# Streamlit UI
st.title("📊 Sentiment Analysis App")
user_input = st.text_area("Enter your review:")

if st.button("Predict"):
    if user_input.strip() != "":
        sentiment, confidence = predict_sentiment(user_input)
        if confidence is not None:
            st.success(f"Predicted Sentiment: {sentiment}\nConfidence Score: {confidence:.2f}")
        else:
            st.success(f"Predicted Sentiment: {sentiment}")
    else:
        st.warning("Please enter a review first.")
