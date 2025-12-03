import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

def load_and_group(csv_path: str):
    import pandas as pd
    import numpy as np
    import os

    # Try UTF-8 then try latin1
    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin1")

    # Replace NaN or floats in Word/Tag with valid placeholders
    df['Word'] = df['Word'].astype(str)
    df['Tag'] = df['Tag'].astype(str)

    # Drop rows where Sentence # is missing
    df = df.dropna(subset=['Sentence #'])

    # Group sentences
    grouped = df.groupby('Sentence #').apply(
        lambda g: (g['Word'].tolist(), g['Tag'].tolist())
    )

    return list(grouped)

def split_data(sentences, test_size=0.2, val_size=0.1, random_state=42):
    train_val, test = train_test_split(sentences, test_size=test_size, random_state=random_state)
    train, val = train_test_split(train_val, test_size=val_size/(1-test_size), random_state=random_state)
    return train, val, test

if __name__ == "__main__":
    data = load_and_group("../data/ner_dataset.csv")
    train, val, test = split_data(data)
    joblib.dump({"train": train, "val": val, "test": test}, "../data/splits.pkl")
    print("Saved splits:", len(train), len(val), len(test))
