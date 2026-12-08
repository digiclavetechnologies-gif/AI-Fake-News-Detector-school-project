import re  # Use regular expressions to clean URLs and punctuation.
from functools import lru_cache  # Avoid recreating NLTK tools for every article.

import nltk  # Check for and download NLTK resources.
from nltk.corpus import stopwords  # Get the English stopword list.
from nltk.stem import WordNetLemmatizer  # Reduce words to their base form.


@lru_cache(maxsize=1)  # Load resources only once.
def _get_nltk_tools() -> tuple[set[str], WordNetLemmatizer]:  # Prepare the text-cleaning tools once.
    for package in ["stopwords", "wordnet"]:  # Check the required NLTK data packages.
        try:  # First check whether the data is already downloaded.
            nltk.data.find(f"corpora/{package}")  # Look for the NLTK resource.
        except LookupError:  # Download the resource if it is missing.
            if not nltk.download(package, quiet=True):  # Check whether the download succeeded.
                raise RuntimeError(f"Could not download NLTK {package}; check your internet connection.")  # Report failure.

    stop_words = set(stopwords.words("english"))  # Get common English words.
    lemmatizer = WordNetLemmatizer()  # Create a lemmatizer.
    return stop_words, lemmatizer  # Return both tools to the cleaning function.


def clean_text(text: str) -> str:  # Clean text for both model training and the app.
    if not isinstance(text, str):  # Check whether the input is text.
        return ""  # Return an empty string for invalid input.
    text = text.lower()  # Convert all letters to lowercase.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # Remove web links.
    text = re.sub(r"[^a-z\s]", " ", text)  # Remove punctuation and numbers.
    words = text.split()  # Split the sentence into words.
    stop_words, lemmatizer = _get_nltk_tools()  # Get the cached NLTK tools.
    clean_words = [  # Remove stopwords and reduce the other words to their base forms.
        lemmatizer.lemmatize(word)  # Reduce one word to its base form.
        for word in words  # Process each word.
        if word not in stop_words  # Skip common stopwords.
    ]  # Finish building the cleaned word list.
    return " ".join(clean_words)  # Join the cleaned words into a sentence.
