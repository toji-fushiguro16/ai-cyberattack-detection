"""
predict.py
----------
Loads the trained model + saved preprocessing artifacts and runs
predictions on new network-traffic records (CSV, same 41 NSL-KDD columns,
no label column required).

Usage:
    python predict.py --input data/sample_traffic.csv --model models/final_model.keras
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from preprocess import CATEGORICAL_COLS


def parse_args():
    p = argparse.ArgumentParser(description="Run predictions with the trained model")
    p.add_argument("--input", required=True, help="CSV file with feature columns (no label)")
    p.add_argument("--model", default="models/final_model.keras")
    p.add_argument("--models_dir", default="models")
    return p.parse_args()


def load_artifacts(models_dir):
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    encoders = joblib.load(os.path.join(models_dir, "categorical_encoders.pkl"))
    feature_columns = joblib.load(os.path.join(models_dir, "feature_columns.pkl"))
    label_encoder_path = os.path.join(models_dir, "label_encoder.pkl")
    label_encoder = joblib.load(label_encoder_path) if os.path.exists(label_encoder_path) else None
    return scaler, encoders, feature_columns, label_encoder


def main():
    args = parse_args()

    print("[INFO] Loading model and preprocessing artifacts...")
    model = keras.models.load_model(args.model)
    scaler, encoders, feature_columns, label_encoder = load_artifacts(args.models_dir)

    df = pd.read_csv(args.input)

    # Encode categorical columns using the saved encoders
    for col in CATEGORICAL_COLS:
        le = encoders[col]
        df[col] = df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
        df[col] = le.transform(df[col])

    X = df[feature_columns].values.astype(np.float32)
    X = scaler.transform(X)

    preds = model.predict(X)

    if preds.ndim == 1 or preds.shape[1] == 1:
        probs = preds.ravel()
        labels = (probs >= 0.5).astype(int)
        results = pd.DataFrame({
            "prediction": ["attack" if l == 1 else "normal" for l in labels],
            "attack_probability": probs,
        })
    else:
        labels = np.argmax(preds, axis=1)
        class_names = label_encoder.classes_ if label_encoder is not None else labels
        results = pd.DataFrame({
            "prediction": [class_names[l] for l in labels],
            "confidence": preds.max(axis=1),
        })

    print(results)
    out_path = "predictions.csv"
    results.to_csv(out_path, index=False)
    print(f"[INFO] Predictions saved to {out_path}")


if __name__ == "__main__":
    main()
