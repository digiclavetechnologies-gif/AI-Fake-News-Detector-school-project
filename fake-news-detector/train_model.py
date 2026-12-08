from pathlib import Path  # Build file paths reliably across operating systems.

import joblib  # Save the model and vectorizer to files.
import pandas as pd  # Read the CSV dataset.
from sklearn.feature_extraction.text import TfidfVectorizer  # Convert text into numeric features.
from sklearn.linear_model import LogisticRegression  # Create the classification model.
from sklearn.metrics import accuracy_score, confusion_matrix  # Calculate accuracy and the confusion matrix.
from sklearn.model_selection import train_test_split  # Split data into training and testing sets.

from text_utils import clean_text  # Use the same text cleaning for training and the app.

PROJECT_DIR = Path(__file__).resolve().parent  # Get the project folder path.
DATA_PATH = PROJECT_DIR / "data" / "news.csv"  # Set the dataset file path.
MODEL_PATH = PROJECT_DIR / "model.pkl"  # Set the trained model output path.
VECTORIZER_PATH = PROJECT_DIR / "vectorizer.pkl"  # Set the TF-IDF vectorizer output path.


def main() -> None:  # Run the complete model training process.
    if not DATA_PATH.exists():  # Check whether the dataset file exists.
        raise FileNotFoundError(  # Show a clear error if the dataset is missing.
            f"Dataset not found: {DATA_PATH}\n"  # Show the expected dataset path.
            "Place Kaggle Fake.csv and True.csv in data/raw/, "  # Explain where to put the source files.
            "then run `python merge_dataset.py`."  # Give the merge command.
        )  # End the error message.

    data = pd.read_csv(DATA_PATH)  # Load the CSV dataset.
    data.columns = data.columns.str.strip().str.lower()  # Standardize the column names.
    if "label" not in data.columns:  # Check for the label column.
        raise ValueError("The CSV must have a label column: 0=Fake and 1=Real.")  # Explain the required format.

    if "title" in data.columns and "text" in data.columns:  # Combine the title and article when both exist.
        title = data["title"].fillna("").astype(str)  # Replace missing titles with empty text.
        article = data["text"].fillna("").astype(str)  # Replace missing articles with empty text.
        data["text"] = (title + " " + article).str.strip()  # Put the title and article in the text column.
    elif "text" not in data.columns:  # Check whether the required text column is missing.
        raise ValueError("The CSV must have a text column or both title and text columns.")  # Explain the format.

    data = data.dropna(subset=["text", "label"]).copy()  # Remove rows with missing text or labels.
    data["label"] = pd.to_numeric(data["label"], errors="coerce")  # Convert labels to numbers.
    data = data.dropna(subset=["label"])  # Remove rows with invalid labels.
    data = data[data["label"].isin([0, 1])].copy()  # Keep only Fake=0 and Real=1 labels.
    data["text"] = data["text"].astype(str).str.strip()  # Remove spaces around the text.
    data = data[data["text"] != ""]  # Remove rows with empty text.
    if data["label"].nunique() != 2:  # Check that both classes are present.
        raise ValueError("The dataset must contain both labels: 0=Fake and 1=Real.")  # Explain the requirement.

    texts = data["text"].apply(clean_text)  # Clean every article.
    labels = data["label"].astype(int)  # Store the labels as integers.
    has_words = texts.str.strip() != ""  # Find text that is not empty after cleaning.
    texts = texts[has_words]  # Keep only usable text.
    labels = labels[has_words]  # Keep the labels for the usable text.
    if labels.nunique() != 2 or labels.value_counts().min() < 2:  # Check that each class has enough examples.
        raise ValueError("Each label needs at least two usable news rows after cleaning.")  # Explain the requirement.

    X_train, X_test, y_train, y_test = train_test_split(  # Split the dataset into 80% training and 20% testing.
        texts, labels, test_size=0.2, random_state=42, stratify=labels  # Preserve the class balance in each set.
    )  # Finish the train-test split.

    vectorizer = TfidfVectorizer(max_features=5000)  # Convert text into TF-IDF features.
    X_train_tfidf = vectorizer.fit_transform(X_train)  # Learn the vocabulary from training data.
    X_test_tfidf = vectorizer.transform(X_test)  # Transform test text with the same vocabulary.
    model = LogisticRegression(max_iter=1000)  # Create the Logistic Regression classifier.
    model.fit(X_train_tfidf, y_train)  # Train the model on the training examples.
    predictions = model.predict(X_test_tfidf)  # Predict labels for the test data.

    accuracy = accuracy_score(y_test, predictions)  # Calculate the proportion of correct predictions.
    print(f"Accuracy: {accuracy:.2%}")  # Display accuracy as a percentage.
    print("Confusion matrix (rows=actual, columns=predicted; labels 0, 1):")  # Explain the matrix layout.
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))  # Print the confusion matrix.
    joblib.dump(model, MODEL_PATH)  # Save the trained model.
    joblib.dump(vectorizer, VECTORIZER_PATH)  # Save the vectorizer.
    print(f"Model saved: {MODEL_PATH}")  # Show the model output path.
    print(f"Vectorizer saved: {VECTORIZER_PATH}")  # Show the vectorizer output path.


if __name__ == "__main__":  # Start training only when this file is run directly.
    main()  # Run the training function.
