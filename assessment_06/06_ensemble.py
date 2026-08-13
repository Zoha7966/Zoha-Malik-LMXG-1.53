"""
STEP 6: Ensemble -- BiLSTM + TF-IDF/LinearSVC
------------------------------------------------
Run AFTER 04_train.py has produced best_model.pt.
Run: python 06_ensemble.py

Why this helps:
The BiLSTM (with pretrained embeddings) is good at semantic/contextual
signal. A TF-IDF + LinearSVC model is good at exact discriminative
tokens (ticker symbols, proper nouns, rare-but-decisive words) that get
smoothed out by dense embeddings. They tend to make DIFFERENT mistakes,
especially on the Business<->Markets boundary, so averaging their
predicted probabilities usually recovers a few points of accuracy that
neither model gets alone.

This script:
1. Trains TF-IDF + calibrated LinearSVC on the same train split.
2. Gets BiLSTM softmax probabilities on val + test (loads best_model.pt).
3. Grid-searches the blend weight alpha on the VAL set (never on test)
   to maximize macro-F1.
4. Reports final test accuracy/F1 for: BiLSTM alone, SVM alone, and the
   best ensemble -- so you can see the actual gain.
"""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from importlib import import_module

dataset_mod = import_module("02_dataset")
model_mod = import_module("03_model")

NewsTitleDataset = dataset_mod.NewsTitleDataset
load_vocab = dataset_mod.load_vocab
load_config = dataset_mod.load_config
BiLSTMClassifier = model_mod.BiLSTMClassifier

HIDDEN_DIM = 192
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_bilstm_probs(model, loader):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for ids, lengths, labels in loader:
            ids, lengths = ids.to(DEVICE), lengths.to(DEVICE)
            logits = model(ids, lengths)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(labels.numpy())
    return np.vstack(all_probs), np.array(all_labels)


def report(name, labels, probs, target_names):
    preds = probs.argmax(axis=1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    print(f"\n--- {name} ---  acc={acc:.4f}  macro_f1={f1:.4f}")
    return acc, f1, preds


def main():
    vocab = load_vocab()
    config = load_config()

    with open("label_map.json") as f:
        label_map = json.load(f)
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    target_names = [id2label[i] for i in range(len(id2label))]

    train_df = pd.read_pickle("train_df.pkl")
    val_df = pd.read_pickle("val_df.pkl")
    test_df = pd.read_pickle("test_df.pkl")

    # ---------------- TF-IDF + LinearSVC ----------------
    print("Training TF-IDF + LinearSVC...")
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    X_train = tfidf.fit_transform(train_df["clean_title"])
    X_val = tfidf.transform(val_df["clean_title"])
    X_test = tfidf.transform(test_df["clean_title"])

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    base_svc = LinearSVC(class_weight="balanced", C=1.0, max_iter=5000)
    svc = CalibratedClassifierCV(base_svc, cv=3)  # gives predict_proba
    svc.fit(X_train, y_train)

    svm_val_probs = svc.predict_proba(X_val)
    svm_test_probs = svc.predict_proba(X_test)

    # ---------------- BiLSTM ----------------
    print("Loading BiLSTM (best_model.pt)...")
    val_ds = NewsTitleDataset(val_df, vocab, config["max_len"])
    test_ds = NewsTitleDataset(test_df, vocab, config["max_len"])
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = BiLSTMClassifier(
        vocab_size=config["vocab_size"],
        emb_dim=config["emb_dim"],
        hidden_dim=HIDDEN_DIM,
        num_classes=config["num_classes"],
    ).to(DEVICE)
    model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))

    bilstm_val_probs, val_labels_check = get_bilstm_probs(model, val_loader)
    bilstm_test_probs, test_labels_check = get_bilstm_probs(model, test_loader)
    assert (val_labels_check == y_val).all()
    assert (test_labels_check == y_test).all()

    # ---------------- grid-search blend weight on VAL only ----------------
    best_alpha, best_val_f1 = 0.5, -1
    for alpha in np.arange(0.0, 1.01, 0.05):
        blend = alpha * bilstm_val_probs + (1 - alpha) * svm_val_probs
        f1 = f1_score(y_val, blend.argmax(axis=1), average="macro")
        if f1 > best_val_f1:
            best_val_f1, best_alpha = f1, alpha
    print(f"\nBest blend weight found on VAL set: alpha={best_alpha:.2f} "
          f"(bilstm_weight={best_alpha:.2f}, svm_weight={1 - best_alpha:.2f}) "
          f"-> val macro_f1={best_val_f1:.4f}")

    # ---------------- final comparison on TEST ----------------
    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)

    report("BiLSTM alone", y_test, bilstm_test_probs, target_names)
    report("TF-IDF + LinearSVC alone", y_test, svm_test_probs, target_names)

    ensemble_test_probs = best_alpha * bilstm_test_probs + (1 - best_alpha) * svm_test_probs
    acc, f1, ensemble_preds = report("ENSEMBLE (best)", y_test, ensemble_test_probs, target_names)

    print("\nClassification report -- ensemble:")
    print(classification_report(y_test, ensemble_preds, target_names=target_names, digits=4))
    print("Confusion matrix (rows=true, cols=predicted):")
    print(target_names)
    print(confusion_matrix(y_test, ensemble_preds))


if __name__ == "__main__":
    main()