"""
STEP 5: Evaluation on TEST set
--------------------------------
Run: python 05_evaluate.py
Loads best_model.pt (saved by 04_train.py) and reports final metrics.
"""

import json
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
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


def main():
    vocab = load_vocab()
    config = load_config()
    emb_dim = config["emb_dim"]

    with open("label_map.json") as f:
        label_map = json.load(f)
    id2label = {int(k): v for k, v in label_map["id2label"].items()}

    test_df = pd.read_pickle("test_df.pkl")
    test_ds = NewsTitleDataset(test_df, vocab, config["max_len"])
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = BiLSTMClassifier(
        vocab_size=config["vocab_size"],
        emb_dim=emb_dim,
        hidden_dim=HIDDEN_DIM,
        num_classes=config["num_classes"],
    ).to(DEVICE)
    model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for ids, lengths, labels in test_loader:
            ids, lengths = ids.to(DEVICE), lengths.to(DEVICE)
            logits = model(ids, lengths)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    target_names = [id2label[i] for i in range(len(id2label))]

    print("=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)
    print(classification_report(all_labels, all_preds, target_names=target_names, digits=4))

    print("Confusion matrix (rows=true, cols=predicted):")
    print(target_names)
    print(confusion_matrix(all_labels, all_preds))


if __name__ == "__main__":
    main()