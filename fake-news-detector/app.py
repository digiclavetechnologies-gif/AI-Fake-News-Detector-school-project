from pathlib import Path  # Build file paths reliably across operating systems.

import joblib  # Load the saved model files.
import streamlit as st  # Create the web app.

from text_utils import clean_text  # Clean input news the same way as training.

PROJECT_DIR = Path(__file__).resolve().parent  # Get the project folder path.
MODEL_PATH = PROJECT_DIR / "model.pkl"  # Set the model file path.
VECTORIZER_PATH = PROJECT_DIR / "vectorizer.pkl"  # Set the TF-IDF file path.

st.set_page_config(page_title="AI Fake News Detector")  # Set the browser tab title.
st.title("AI Fake News Detector")  # Show the app title.
st.write("Paste a news headline or article to get a prediction.")  # Show a short introduction.

if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():  # Check that both saved files exist.
    st.error("Model files are missing. Run `python train_model.py` first.")  # Explain how to create them.
    st.stop()  # Stop the app if the model files are missing.

model = joblib.load(MODEL_PATH)  # Load the saved Logistic Regression model.
vectorizer = joblib.load(VECTORIZER_PATH)  # Load the saved TF-IDF vectorizer.
news_text = st.text_area("Paste a news headline or article here:")  # Show the news input box.

if st.button("Check News"):  # Run the prediction when the button is clicked.
    if not news_text.strip():  # Check whether the input is empty.
        st.warning("Please paste some news text first.")  # Ask the user to enter text.
    else:  # Predict when the input is not empty.
        try:  # Handle missing NLTK data with a clear message.
            cleaned_text = clean_text(news_text)  # Remove punctuation, stopwords, and numbers.
        except (LookupError, RuntimeError) as error:  # Catch unavailable NLTK data.
            st.error(f"Could not load NLTK resources: {error}")  # Show the error and next step.
            st.stop()  # Stop prediction after an error.
        if not cleaned_text:  # Check whether any words remain after cleaning.
            st.warning("No usable words were found in the text.")  # Explain why prediction cannot continue.
        else:  # Send the cleaned text to the model.
            text_features = vectorizer.transform([cleaned_text])  # Convert news text to TF-IDF features.
            prediction = int(model.predict(text_features)[0])  # Get the 0 or 1 prediction.
            probabilities = model.predict_proba(text_features)[0]  # Get probabilities for both labels.
            label_probabilities = dict(zip(model.classes_, probabilities))  # Match probabilities to labels.
            fake_percent = label_probabilities.get(0, 0) * 100  # Convert fake probability to a percentage.
            real_percent = label_probabilities.get(1, 0) * 100  # Convert real probability to a percentage.
            if prediction == 1:  # Label 1 means real news.
                st.success("REAL NEWS")  # Show the green success message.
            else:  # Label 0 means fake news.
                st.error("FAKE NEWS")  # Show the red error message.
            st.write(f"Real probability: **{real_percent:.2f}%**")  # Show the real probability.
            st.write(f"Fake probability: **{fake_percent:.2f}%**")  # Show the fake probability.
