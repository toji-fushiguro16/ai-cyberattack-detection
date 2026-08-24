"""
train.py
--------
Main entry point: preprocesses the NSL-KDD data, trains the DNN,
evaluates it, and saves the trained model + plots.

Usage:
    python train.py --train data/KDDTrain+.txt --test data/KDDTest+.txt
    python train.py --train data/KDDTrain+.txt --test data/KDDTest+.txt --multiclass
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from model import build_dnn_model
from preprocess import preprocess


def parse_args():
    p = argparse.ArgumentParser(description="Train the cyberattack detection model")
    p.add_argument("--train", default="data/KDDTrain+.txt", help="Path to training file")
    p.add_argument("--test", default="data/KDDTest+.txt", help="Path to test file")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--multiclass", action="store_true",
                    help="Use 5-class attack categories instead of binary normal/attack")
    p.add_argument("--models_dir", default="models")
    p.add_argument("--outputs_dir", default="outputs")
    return p.parse_args()


def plot_history(history, outputs_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["loss"], label="train_loss")
    axes[0].plot(history.history["val_loss"], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="train_acc")
    axes[1].plot(history.history["val_accuracy"], label="val_acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "training_history.png"), dpi=150)
    plt.close()


def plot_confusion_matrix(cm, class_names, outputs_dir):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


def main():
    args = parse_args()
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.outputs_dir, exist_ok=True)

    binary = not args.multiclass
    print(f"[INFO] Mode: {'binary (normal vs attack)' if binary else 'multiclass (5 categories)'}")

    print("[INFO] Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, num_classes = preprocess(
        args.train, args.test, save_dir=args.models_dir, binary=binary
    )
    print(f"[INFO] Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    print("[INFO] Building model...")
    model = build_dnn_model(input_dim=X_train.shape[1], num_classes=num_classes)
    model.summary()

    checkpoint_path = os.path.join(args.models_dir, "best_model.keras")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True),
    ]

    print("[INFO] Training...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    plot_history(history, args.outputs_dir)

    print("[INFO] Evaluating on test set...")
    if num_classes == 2:
        y_prob = model.predict(X_test).ravel()
        y_pred = (y_prob >= 0.5).astype(int)
        class_names = ["normal", "attack"]
    else:
        y_prob = model.predict(X_test)
        y_pred = np.argmax(y_prob, axis=1)
        import joblib
        label_encoder = joblib.load(os.path.join(args.models_dir, "label_encoder.pkl"))
        class_names = list(label_encoder.classes_)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n[RESULTS] Accuracy:  {acc:.4f}")
    print(f"[RESULTS] Precision: {prec:.4f}")
    print(f"[RESULTS] Recall:    {rec:.4f}")
    print(f"[RESULTS] F1-score:  {f1:.4f}\n")

    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, class_names, args.outputs_dir)

    # Save final model too (in case checkpoint wasn't the last epoch)
    model.save(os.path.join(args.models_dir, "final_model.keras"))
    print(f"[INFO] Model saved to {args.models_dir}/")
    print(f"[INFO] Plots saved to {args.outputs_dir}/")


if __name__ == "__main__":
    main()
