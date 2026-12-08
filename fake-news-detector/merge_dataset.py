from pathlib import Path  # Build paths for the data files.

import pandas as pd  # Read and combine CSV files.

PROJECT_DIR = Path(__file__).resolve().parent  # Get the project folder path.
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"  # Set the folder for the original Kaggle files.
OUTPUT_PATH = PROJECT_DIR / "data" / "news.csv"  # Set the merged dataset output path.


def read_kaggle_file(path: Path, label: int) -> pd.DataFrame:  # Read one Kaggle CSV file.
    if not path.exists():  # Check whether the input file exists.
        raise FileNotFoundError(f"File not found: {path}")  # Show the missing file path.
    data = pd.read_csv(path)  # Read the Kaggle CSV with pandas.
    data.columns = data.columns.str.strip().str.lower()  # Standardize the column names.
    if "title" not in data.columns or "text" not in data.columns:  # Check for required columns.
        raise ValueError(f"{path.name} must contain title and text columns.")  # Explain the required format.
    title = data["title"].fillna("").astype(str).str.strip()  # Replace missing titles with empty text.
    article = data["text"].fillna("").astype(str).str.strip()  # Replace missing articles with empty text.
    data["text"] = (title + " " + article).str.strip()  # Combine the title and article in the text column.
    data["label"] = label  # Set the numeric Fake or Real label.
    data = data[data["text"] != ""]  # Remove rows with empty news text.
    return data[["text", "label"]]  # Return only the required columns.


def main() -> None:  # Start combining the two CSV files.
    fake_news = read_kaggle_file(RAW_DATA_DIR / "Fake.csv", 0)  # Assign label 0 to fake news.
    real_news = read_kaggle_file(RAW_DATA_DIR / "True.csv", 1)  # Assign label 1 to real news.
    news = pd.concat([fake_news, real_news], ignore_index=True)  # Combine both datasets.
    news = news.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle the rows.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)  # Create the output folder if needed.
    news.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")  # Save the combined CSV.
    print(f"Dataset created: {OUTPUT_PATH}")  # Show the output file path.
    print(f"Total rows: {len(news)}")  # Show the number of dataset rows.
    print("Labels: 0 = Fake, 1 = Real")  # Show the label mapping.


if __name__ == "__main__":  # Start merging only when this file is run directly.
    main()  # Run the merge function.
