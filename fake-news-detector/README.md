# AI Fake News Detector

## 1. Prepare the Kaggle dataset

1. Find and download the **Fake and Real News Dataset** ZIP file from Kaggle.
2. Extract the ZIP file.
3. Place `Fake.csv` and `True.csv` in the project's `data/raw/` folder.
4. From the project folder, run `python merge_dataset.py`. The script combines `title` and `text` into `data/news.csv`. Label `0` means Fake and label `1` means Real.

The dataset files are not included in this repository; download them separately and place them in `data/raw/`.

## 2. Set up and run on Windows

Install Python 3.10 or later and select **Add python.exe to PATH** in the installer. Restart the terminal and verify the installation with `python --version`.

```powershell
cd fake-news-detector
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python merge_dataset.py
python train_model.py
streamlit run streamlit_app.py
```

If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same terminal, then activate the environment again. Alternatively, use Command Prompt and run `.venv\Scripts\activate.bat`.

## 3. How the model works

`train_model.py` reads the CSV, removes rows with missing values, converts text to lowercase, and removes URLs, punctuation, numbers, and English stopwords. The NLTK lemmatizer reduces words to their base forms. TF-IDF converts text into numbers, and Logistic Regression uses those numbers to classify news as Fake or Real. The data is split into 80% training and 20% testing. Accuracy and the confusion matrix are printed in the terminal. The trained files are saved as `model.pkl` and `vectorizer.pkl`.

Paste an article into the app and click **Check News**. The app displays the prediction and probabilities for both classes.

## 4. School project report

- **Project title:** AI Fake News Detector
- **Objective:** Classify news text as Fake or Real using a machine-learning model.
- **Problem statement:** Online news is easy to access, but checking every claim manually can be difficult and time-consuming.
- **Tools used:** Python, pandas, scikit-learn, NLTK, Streamlit, and joblib.
- **Dataset:** Kaggle Fake and Real News Dataset. `Fake.csv` receives label 0 and `True.csv` receives label 1; the title and article text are combined.
- **Methodology:** Text cleaning → 80/20 stratified split → TF-IDF → Logistic Regression → evaluation with accuracy and a confusion matrix.
- **TF-IDF:** Converts words into numbers. Common words receive lower weights, while words that are more informative for an article receive higher weights.
- **Logistic Regression:** Learns from labeled examples and classifies input into two groups: Fake (0) or Real (1).
- **Results:** Record the accuracy and confusion matrix printed after training. Accuracy is `correct predictions / total predictions`. Matrix rows are actual labels and columns are predicted labels, in the order 0, 1.
- **Limitations:** The model learns patterns in its dataset and does not verify every claim. It may make mistakes on new topics, satire, biased data, short headlines, or text in languages other than English. A probability is not factual certainty.
- **Future scope:** Retrain with newer verified data, support multiple languages, and add human fact-checking with links to trusted sources.

## 5. Common errors

- **`data/news.csv` is missing:** Place Kaggle's `Fake.csv` and `True.csv` files in `data/raw/`, then run `python merge_dataset.py`.
- **`Fake.csv` or `True.csv` is missing:** Check the filenames and confirm that both files are directly inside `data/raw/`.
- **NLTK `stopwords` or `wordnet` is missing:** Connect to the internet and run `python -m nltk.downloader stopwords wordnet`.
- **`model.pkl` or `vectorizer.pkl` is missing:** Run `python train_model.py` successfully first.
- **The `streamlit` command is not found:** Activate the virtual environment, install requirements with `python -m pip install -r requirements.txt`, then run `python -m streamlit run streamlit_app.py`.
- **PowerShell blocks activation:** Use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` or activate from Command Prompt with `.venv\Scripts\activate.bat`.
# AI-Fake-News-Detector-school-project
