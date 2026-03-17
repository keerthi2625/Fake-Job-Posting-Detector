"""
train_model.py
--------------
End-to-end training pipeline for the Fake Job Detector.

Usage (after placing the Kaggle CSV in the backend folder):
    python train_model.py

Outputs saved to backend/:
    model.h5        – trained Keras model
    tokenizer.pkl   – fitted SimpleTokenizer
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

# ── Local imports ──────────────────────────────────────────────────────────────
from preprocess import clean_text, combine_fields, SimpleTokenizer, pad_sequence, MAX_SEQUENCE_LEN
from model import build_bilstm_model

# ── Config ─────────────────────────────────────────────────────────────────────
DATASET_PATH   = os.path.join(os.path.dirname(__file__), "fake_job_postings.csv")
MODEL_OUT      = os.path.join(os.path.dirname(__file__), "model.h5")
TOKENIZER_OUT  = os.path.join(os.path.dirname(__file__), "tokenizer.pkl")

EMBED_DIM    = 128
LSTM_UNITS   = 64
MAX_LEN      = MAX_SEQUENCE_LEN
BATCH_SIZE   = 64
EPOCHS       = 25          # early stopping will kick in around epoch 6 per the paper
VAL_SPLIT    = 0.10        # 10 % validation
TEST_SPLIT   = 0.10        # 10 % test  (remaining 80 % = train)
RANDOM_SEED  = 42


# ── 1. Load Dataset ────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    print(f"[INFO] Loading dataset from: {path}")
    if not os.path.exists(path):
        print(
            "[ERROR] Dataset not found!\n"
            "  Download from Kaggle:\n"
            "  https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction\n"
            "  and place 'fake_job_postings.csv' inside the backend/ folder."
        )
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"[INFO] Loaded {len(df)} records | Fake: {df['fraudulent'].sum()} | Real: {(df['fraudulent']==0).sum()}")
    return df


# ── 2. Build Combined Text Column ──────────────────────────────────────────────
def prepare_texts(df: pd.DataFrame) -> list:
    texts = []
    for _, row in df.iterrows():
        combined = combine_fields({
            "title":           row.get("title", ""),
            "company_profile": row.get("company_profile", ""),
            "description":     row.get("description", ""),
            "requirements":    row.get("requirements", ""),
            "benefits":        row.get("benefits", ""),
            "location":        row.get("location", ""),
            "industry":        row.get("industry", ""),
            "salary_range":    row.get("salary_range", ""),
        })
        texts.append(clean_text(combined))
    return texts


# ── 3. Tokenize & Pad ──────────────────────────────────────────────────────────
def tokenize_and_pad(texts: list, tokenizer: SimpleTokenizer) -> np.ndarray:
    sequences = [tokenizer.text_to_sequence(t) for t in texts]
    padded    = np.array([pad_sequence(s, MAX_LEN) for s in sequences], dtype=np.int32)
    return padded


# ── 4. Main Training Flow ──────────────────────────────────────────────────────
def main():
    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Load
    df = load_data(DATASET_PATH)
    df.fillna("", inplace=True)

    labels = df["fraudulent"].values.astype(np.float32)

    # Prepare texts
    print("[INFO] Preprocessing texts …")
    texts = prepare_texts(df)

    # Train / val / test split (stratified to preserve class ratio)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        texts, labels, test_size=TEST_SPLIT, stratify=labels, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=VAL_SPLIT / (1 - TEST_SPLIT),
        stratify=y_train_val,
        random_state=RANDOM_SEED,
    )
    print(f"[INFO] Split → train: {len(X_train)} | val: {len(X_val)} | test: {len(X_test)}")

    # Fit tokenizer on TRAIN only (prevent data leakage)
    print("[INFO] Building vocabulary …")
    tokenizer = SimpleTokenizer()
    tokenizer.fit(X_train)
    print(f"[INFO] Vocabulary size: {tokenizer.vocab_size()}")

    # Pad sequences
    X_train_pad = tokenize_and_pad(X_train, tokenizer)
    X_val_pad   = tokenize_and_pad(X_val,   tokenizer)
    X_test_pad  = tokenize_and_pad(X_test,  tokenizer)

    # Handle class imbalance via class weights
    classes = np.unique(y_train)
    cw = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(enumerate(cw))
    print(f"[INFO] Class weights: {class_weights}")

    # Build model
    print("[INFO] Building BiLSTM model …")
    model = build_bilstm_model(
        vocab_size=tokenizer.vocab_size(),
        embed_dim=EMBED_DIM,
        lstm_units=LSTM_UNITS,
        max_len=MAX_LEN,
    )
    model.summary()

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_OUT, monitor="val_auc", save_best_only=True, mode="max", verbose=1
        ),
    ]

    # Train
    print("[INFO] Training …")
    history = model.fit(
        X_train_pad, y_train,
        validation_data=(X_val_pad, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # Evaluate on test set
    print("\n[INFO] Evaluating on test set …")
    loss, acc, auc = model.evaluate(X_test_pad, y_test, verbose=0)
    print(f"[RESULT] Test Accuracy: {acc*100:.2f}% | Test AUC: {auc:.4f} | Loss: {loss:.4f}")

    # Save tokenizer
    tokenizer.save(TOKENIZER_OUT)
    print(f"[INFO] Tokenizer saved → {TOKENIZER_OUT}")
    print(f"[INFO] Model saved    → {MODEL_OUT}")
    print("[INFO] Training complete!")


if __name__ == "__main__":
    main()
