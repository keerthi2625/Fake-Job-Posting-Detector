"""
model.py
--------
Defines the Bidirectional LSTM architecture described in the paper:
  "Detecting Fake Job Postings Using Bidirectional LSTM"

Architecture summary:
  Input → Embedding → BiLSTM → BiLSTM → GlobalMaxPool → Dense → Dropout → Dense(sigmoid)
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


def build_bilstm_model(
    vocab_size: int,
    embed_dim: int = 128,
    lstm_units: int = 64,
    max_len: int = 300,
    dropout_rate: float = 0.3,
) -> Model:
    """
    Build and return the compiled Bidirectional LSTM model.

    Parameters
    ----------
    vocab_size   : number of unique tokens (from tokenizer)
    embed_dim    : dimensionality of the word embedding vectors
    lstm_units   : number of units in each LSTM layer
    max_len      : fixed input sequence length
    dropout_rate : fraction of neurons to drop during training
    """

    # ── Input ──────────────────────────────────────────────────────────────────
    inp = layers.Input(shape=(max_len,), name="text_input")

    # ── Embedding ──────────────────────────────────────────────────────────────
    # Converts integer token IDs → dense vectors of size embed_dim
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        input_length=max_len,
        name="embedding",
    )(inp)

    # ── Bidirectional LSTM (layer 1) ───────────────────────────────────────────
    # return_sequences=True so the second BiLSTM gets the full sequence
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True, dropout=0.2),
        name="bilstm_1",
    )(x)

    # ── Bidirectional LSTM (layer 2) ───────────────────────────────────────────
    # return_sequences=True → feed into GlobalMaxPooling
    x = layers.Bidirectional(
        layers.LSTM(lstm_units // 2, return_sequences=True, dropout=0.2),
        name="bilstm_2",
    )(x)

    # ── Global Max Pooling ─────────────────────────────────────────────────────
    # Reduces (batch, timesteps, features) → (batch, features)
    x = layers.GlobalMaxPooling1D(name="global_max_pool")(x)

    # ── Fully Connected ────────────────────────────────────────────────────────
    x = layers.Dense(64, activation="relu", name="dense_1")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)

    # ── Output ─────────────────────────────────────────────────────────────────
    # Single neuron with sigmoid → probability [0, 1] of being FAKE
    out = layers.Dense(1, activation="sigmoid", name="sigmoid_output")(x)

    model = Model(inputs=inp, outputs=out, name="FakeJobDetector_BiLSTM")

    # Compile with binary cross-entropy (binary classification)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    return model


if __name__ == "__main__":
    # Quick sanity check: print model summary
    m = build_bilstm_model(vocab_size=20000)
    m.summary()
