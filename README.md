# Sentiment Analysis App

A Streamlit-based sentiment analysis application using BERT for emotion classification.

## Features

- User authentication (login/signup)
- Real-time sentiment analysis
- Emotion classification with confidence scores
- Interactive visualizations (bar charts and pie charts)
- Beautiful UI with background themes

## Setup

1. Clone the repository:
```bash
git clone https://github.com/Vijaykrishna30/sentiment-analysis.git
cd sentiment-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the BERT model:
   - You'll need to download or train your BERT model
   - Update the `MODEL_PATH` in `app.py` to point to your model location

4. Run the application:
```bash
streamlit run app.py
```

## Usage

1. Create an account or login with existing credentials
2. Enter text in the input area
3. Click "Predict Sentiment" to analyze the emotion
4. View results with confidence scores and visualizations

## Model

This app uses a fine-tuned BERT model for emotion classification with the following labels:
- Positive emotions: happiness, love, surprise, desire
- Negative emotions: sadness, anger, fear, disgust, shame, guilt, sarcasm
- Neutral emotions: neutral, confusion

## Default Login

- Username: admin
- Password: 1234