import os
import joblib
from sklearn_crfsuite import CRF, metrics
from preprocess import load_and_group
from dataset import sentence2features, sentence2labels
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("data", "ner_dataset.csv")

def prepare_crf_data(sentences):
    X = [sentence2features(s[0]) for s in sentences]
    y = [sentence2labels(s[1]) for s in sentences]
    return X, y

def train_and_save_crf():
    print("Loading dataset...")
    data = load_and_group(DATA_PATH)

    train, test = train_test_split(data, test_size=0.2, random_state=42)
    val_size = int(0.1 * len(train))
    val = train[:val_size]
    train = train[val_size:]

    X_train, y_train = prepare_crf_data(train)
    X_val, y_val = prepare_crf_data(val)

    crf = CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=100,
        all_possible_transitions=True,
    )

    print("Training CRF...")
    crf.fit(X_train, y_train)

    print("Evaluating on validation set...")
    y_pred = crf.predict(X_val)

    f1_score = metrics.flat_f1_score(y_val, y_pred, average='weighted')
    classification = metrics.flat_classification_report(y_val, y_pred)

    print("CRF F1 Score:", f1_score)
    print(classification)

    model_path = os.path.join("data", "crf_model.pkl")
    joblib.dump(crf, model_path)
    print("Saved improved model to:", model_path)

if __name__ == "__main__":
    train_and_save_crf()
