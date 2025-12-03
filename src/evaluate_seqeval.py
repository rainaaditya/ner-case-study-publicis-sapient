# src/evaluate_seqeval.py
import joblib
from seqeval.metrics import classification_report
import numpy as np
import os
import sys

# ensure project root is on sys.path so we can import local modules
HERE = os.path.dirname(os.path.abspath(__file__))        # .../ner_case_study/src
PROJECT_ROOT = os.path.normpath(os.path.join(HERE, ".."))  # .../ner_case_study
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# now import local helper functions
from src.preprocess import load_and_group
from src.dataset import sentence2features, sentence2labels

def to_py_str_seqs(seq_of_seqs):
    """
    Ensure the structure is: list[list[str]]
    Convert numpy arrays and numpy.str_ to native python str.
    """
    py = []
    for seq in seq_of_seqs:
        if isinstance(seq, np.ndarray):
            seq = seq.tolist()
        seq = [str(x) for x in seq]
        py.append(seq)
    return py

def evaluate():
    crf_path = os.path.join("data", "crf_model.pkl")
    if not os.path.exists(crf_path):
        raise FileNotFoundError(f"CRF model not found at {crf_path}. Run: python src/train_crf.py")

    crf = joblib.load(crf_path)

    data = load_and_group(os.path.join("data", "ner_dataset.csv"))
    test = data[-5000:] if len(data) >= 5000 else data[-int(len(data)*0.2):]

    X_test = [sentence2features(x[0]) for x in test]
    y_test = [sentence2labels(x[1]) for x in test]

    y_pred = crf.predict(X_test)

    y_test_py = to_py_str_seqs(y_test)
    y_pred_py = to_py_str_seqs(y_pred)

    assert len(y_test_py) == len(y_pred_py)

    print("Entity-level classification report (seqeval):\n")
    print(classification_report(y_test_py, y_pred_py))

if __name__ == "__main__":
    evaluate()
