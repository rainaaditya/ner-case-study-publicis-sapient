# src/predict.py
import os
import joblib
from src.dataset import sentence2features

# compute absolute model path relative to this file
HERE = os.path.dirname(os.path.abspath(__file__))   # .../ner_case_study/src
MODEL_PATH = os.path.normpath(os.path.join(HERE, "..", "data", "baseline.pkl"))

def load_model(path=MODEL_PATH):
    data = joblib.load(path)
    return data['vec'], data['clf']

def predict_sentence(sentence_text, vec=None, clf=None):
    if vec is None or clf is None:
        vec, clf = load_model()
    tokens = sentence_text.split()
    feats = sentence2features(tokens)
    X = vec.transform(feats)
    preds = clf.predict(X)
    return list(zip(tokens, preds))

if __name__ == "__main__":
    s = "Michael Jackson visited New Delhi ."
    print(predict_sentence(s))
