"""
STEP 1: Data Preparation + Pretrained Embedding Matrix
---------------------------------------------------------
Same as before (clean, tokenize, stratified split, vocab) PLUS:
builds a 300-d pretrained embedding matrix (spaCy en_core_web_md,
trained on Common Crawl) for every word in your vocab.

WHY this matters for your 85%+ target:
Your dataset has ~9500 unique words but only 3500 training titles ->
~4500 of those words appear only ONCE. A randomly-initialized embedding
layer has almost no signal to learn good vectors for rare words like
that. Pretrained vectors already encode "bitcoin" and "crypto" as
semantically close, "senator" and "election" as close, etc. -- before
training even starts. This is the difference between ~60% and ~80%+.

Setup (run once):
    pip install spacy
    python -m spacy download en_core_web_md

Run: python 01_data_prep.py
"""

import re
import json
import numpy as np
import pandas as pd
import spacy
from collections import Counter
from sklearn.model_selection import train_test_split

CSV_PATH = "labeled_data.csv"
MIN_FREQ = 1          # keep even rare words -- pretrained vectors cover them
MAX_LEN = 25
RANDOM_STATE = 42
EMB_DIM = 300          # matches en_core_web_md

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str):
    return text.split()


def main():
    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=["Title", "Category"]).reset_index(drop=True)
    df["clean_title"] = df["Title"].apply(clean_text)
    df["tokens"] = df["clean_title"].apply(tokenize)

    classes = sorted(df["Category"].unique().tolist())
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for c, i in label2id.items()}
    df["label"] = df["Category"].map(label2id)

    print("Classes:", label2id)
    print(df["Category"].value_counts())

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=RANDOM_STATE
    )
    print(f"\nTrain: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    # ---- vocab from TRAIN only (still no label leakage) ----
    counter = Counter()
    for toks in train_df["tokens"]:
        counter.update(toks)

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, freq in counter.items():
        if freq >= MIN_FREQ:
            vocab[word] = len(vocab)
    print(f"Vocab size (min_freq={MIN_FREQ}): {len(vocab)}")

    # ---- build pretrained embedding matrix ----
    print("Loading spaCy vectors (en_core_web_md)...")
    nlp = spacy.load("en_core_web_md", disable=["parser", "ner", "tagger", "lemmatizer"])

    rng = np.random.default_rng(RANDOM_STATE)
    emb_matrix = rng.normal(scale=0.1, size=(len(vocab), EMB_DIM)).astype(np.float32)
    emb_matrix[0] = 0.0  # pad -> all zeros

    hits = 0
    for word, idx in vocab.items():
        lex = nlp.vocab[word]
        if lex.has_vector:
            emb_matrix[idx] = lex.vector
            hits += 1
    print(f"Pretrained vector coverage: {hits}/{len(vocab)} ({hits/len(vocab):.1%})")

    np.save("embedding_matrix.npy", emb_matrix)

    train_df.to_pickle("train_df.pkl")
    val_df.to_pickle("val_df.pkl")
    test_df.to_pickle("test_df.pkl")
    with open("vocab.json", "w") as f:
        json.dump(vocab, f)
    with open("label_map.json", "w") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f)
    with open("config.json", "w") as f:
        json.dump({"max_len": MAX_LEN, "vocab_size": len(vocab),
                    "num_classes": len(classes), "emb_dim": EMB_DIM}, f)

    print("\nSaved: train_df.pkl, val_df.pkl, test_df.pkl, vocab.json, "
          "label_map.json, config.json, embedding_matrix.npy")


if __name__ == "__main__":
    main()
