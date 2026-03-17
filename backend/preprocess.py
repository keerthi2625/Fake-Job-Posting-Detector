"""
preprocess.py
-------------
Text preprocessing utilities for the Fake Job Detector.
Handles cleaning, tokenization, and sequence padding.
"""

import sys
sys.modules['preprocess'] = sys.modules[__name__]

import re
import string
import pickle
import numpy as np

# Common English stopwords (no NLTK dependency)
STOPWORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","both","each","few","more","most",
    "other","some","such","no","nor","not","only","own","same","so","than","too",
    "very","s","t","can","will","just","don","should","now","d","ll","m","o",
    "re","ve","y","ain","aren","couldn","didn","doesn","hadn","hasn","haven",
    "isn","ma","mightn","mustn","needn","shan","shouldn","wasn","weren","won","wouldn"
}

MAX_VOCAB_SIZE = 20000   # Maximum number of unique tokens
MAX_SEQUENCE_LEN = 300   # Maximum token length per input


def clean_text(text: str) -> str:
    """
    Clean raw text by:
    - Lowercasing
    - Removing HTML tags
    - Removing URLs
    - Removing punctuation and digits
    - Removing extra whitespace
    - Removing stopwords
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)          # strip HTML tags
    text = re.sub(r"http\S+|www\S+", " ", text)   # strip URLs
    text = re.sub(r"\d+", " ", text)               # remove digits
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


def combine_fields(data: dict) -> str:
    """
    Merge the relevant text fields of a job posting into one string.
    Accepts a dict with keys matching the dataset columns.
    """
    fields = [
        data.get("title", ""),
        data.get("company_profile", ""),
        data.get("description", ""),
        data.get("requirements", ""),
        data.get("benefits", ""),
        data.get("location", ""),
        data.get("industry", ""),
        data.get("salary_range", ""),
    ]
    return " ".join([str(f) for f in fields if f])


class SimpleTokenizer:
    """
    Lightweight word-level tokenizer that:
    - Builds a vocabulary from training data
    - Converts text to integer sequences
    - Supports save/load via pickle
    """

    def __init__(self, max_vocab: int = MAX_VOCAB_SIZE):
        self.max_vocab = max_vocab
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.word_counts: dict = {}

    def fit(self, texts: list):
        """Build vocabulary from a list of cleaned text strings."""
        for text in texts:
            for word in text.split():
                self.word_counts[word] = self.word_counts.get(word, 0) + 1

        # Keep only the most frequent words
        sorted_words = sorted(self.word_counts, key=self.word_counts.get, reverse=True)
        for word in sorted_words[: self.max_vocab - 2]:   # -2 for PAD and UNK
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def text_to_sequence(self, text: str) -> list:
        """Convert a cleaned text string to a list of integer token IDs."""
        return [self.word2idx.get(w, 1) for w in text.split()]  # 1 = <UNK>

    def vocab_size(self) -> int:
        return len(self.word2idx)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "SimpleTokenizer":
        with open(path, "rb") as f:
            return pickle.load(f)


def pad_sequence(seq: list, maxlen: int = MAX_SEQUENCE_LEN) -> np.ndarray:
    """
    Pad or truncate a sequence to a fixed length (post-padding with zeros).
    """
    if len(seq) >= maxlen:
        return np.array(seq[:maxlen], dtype=np.int32)
    padded = seq + [0] * (maxlen - len(seq))
    return np.array(padded, dtype=np.int32)


def preprocess_input(raw: dict, tokenizer: SimpleTokenizer) -> np.ndarray:
    """
    Full pipeline: combine fields → clean → tokenize → pad → return (1, MAX_LEN) array.
    """
    combined = combine_fields(raw)
    cleaned = clean_text(combined)
    seq = tokenizer.text_to_sequence(cleaned)
    padded = pad_sequence(seq)
    return padded.reshape(1, -1)   # shape (1, MAX_SEQUENCE_LEN) for model inference
