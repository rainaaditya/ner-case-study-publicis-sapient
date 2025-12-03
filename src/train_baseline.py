# src/train_baseline.py
import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from dataset import prepare_dataset


def train_and_save(data_pkl="./data/splits.pkl", model_out="./data/baseline.pkl"):
    data = joblib.load(data_pkl)

    train, val, test = data['train'], data['val'], data['test']

    X_train, y_train = prepare_dataset(train)
    X_val, y_val = prepare_dataset(val)

    vec = DictVectorizer(sparse=True)
    X_train_vec = vec.fit_transform(X_train)
    X_val_vec = vec.transform(X_val)

    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train_vec, y_train)

    preds = clf.predict(X_val_vec)
    print("Validation Report:")
    print(classification_report(y_val, preds, zero_division=0))

    joblib.dump({"vec": vec, "clf": clf}, model_out)
    print(f"Saved baseline model to {model_out}")


if __name__ == "__main__":
    train_and_save()
