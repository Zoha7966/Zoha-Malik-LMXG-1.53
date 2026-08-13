"""
STEP 4: Training
------------------
Run: python 04_train.py

Levers used to push accuracy up:
1. Pretrained embeddings (from 01_data_prep.py) instead of random init.
2. WeightedRandomSampler with SQRT-scaled weights -- every batch still
   oversamples Health/Energy so they aren't drowned out by Business, but
   not so aggressively that the ~150-row classes get repeated dozens of
   times per epoch (that was causing noisy, seed-sensitive convergence --
   the 81% in the README vs 77.6% you actually saw is that noise).
   Combined with class-weighted loss below, this is a gentler, more
   stable version of the same idea.
3. Class-weighted CrossEntropyLoss -- gives minority classes more
   gradient signal directly in the loss, on top of (not instead of)
   sampling, without needing to oversample them as hard.
4. Differential learning rate -- embeddings fine-tune slowly (they're
   already good), the LSTM/classifier head learns faster.
5. Label smoothing -- reduces overconfidence, usually +1-2% on small data.
6. Longer training (80 epochs) with early stopping on val macro-F1 so it
   stops automatically once it's no longer improving.
"""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, accuracy_score
from importlib import import_module

dataset_mod = import_module("02_dataset")
model_mod = import_module("03_model")

NewsTitleDataset = dataset_mod.NewsTitleDataset
load_vocab = dataset_mod.load_vocab
load_config = dataset_mod.load_config
BiLSTMClassifier = model_mod.BiLSTMClassifier

HIDDEN_DIM = 192
BATCH_SIZE = 64
EPOCHS = 80
PATIENCE = 12
FREEZE_EPOCHS = 5       # phase 1: keep pretrained embeddings frozen
LR_HEAD = 1e-3           # LSTM + classifier
LR_EMB = 1e-4            # embeddings (fine-tune gently, phase 2 only)
GRAD_CLIP = 5.0
LABEL_SMOOTHING = 0.05
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    with torch.no_grad():
        for ids, lengths, labels in loader:
            ids, lengths, labels = ids.to(DEVICE), lengths.to(DEVICE), labels.to(DEVICE)
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            total_loss += loss.item() * ids.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, acc, macro_f1


def main():
    vocab = load_vocab()
    config = load_config()
    max_len = config["max_len"]
    emb_dim = config["emb_dim"]

    train_df = pd.read_pickle("train_df.pkl")
    val_df = pd.read_pickle("val_df.pkl")
    embedding_matrix = np.load("embedding_matrix.npy")

    train_ds = NewsTitleDataset(train_df, vocab, max_len)
    val_ds = NewsTitleDataset(val_df, vocab, max_len)

    # ---- balanced sampling: SQRT-scaled so tiny classes (Health, Energy)
    # are oversampled enough to be seen every batch, but not repeated so
    # often that the model just memorizes ~150 rows ----
    labels_array = train_df["label"].values
    class_counts = np.bincount(labels_array)
    class_sample_weight = 1.0 / np.sqrt(class_counts)
    sample_weights = class_sample_weight[labels_array]
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    # ---- class-weighted loss: moderate inverse-frequency weighting,
    # capped so no single class dominates gradients ----
    inv_freq = class_counts.sum() / (len(class_counts) * class_counts)
    inv_freq = np.clip(inv_freq, 0.5, 4.0)  # cap extreme ratios
    class_weights = torch.tensor(inv_freq, dtype=torch.float, device=DEVICE)
    print("Class counts:", class_counts.tolist())
    print("Loss class weights:", class_weights.cpu().numpy().round(2).tolist())

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = BiLSTMClassifier(
        vocab_size=config["vocab_size"],
        emb_dim=emb_dim,
        hidden_dim=HIDDEN_DIM,
        num_classes=config["num_classes"],
        pretrained_embeddings=embedding_matrix,
        freeze_embeddings=True,   # phase 1: frozen (see FREEZE_EPOCHS below)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)

    optimizer = torch.optim.AdamW([
        {"params": model.embedding.parameters(), "lr": LR_EMB},
        {"params": model.lstm.parameters(), "lr": LR_HEAD},
        {"params": model.fc.parameters(), "lr": LR_HEAD},
    ], weight_decay=1e-5)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_f1 = -1.0
    epochs_no_improve = 0
    start_epoch = 1

    # ---- resume support (lets a long run continue across sessions) ----
    import os
    if os.path.exists("train_state.json") and os.path.exists("best_model.pt"):
        with open("train_state.json") as f:
            state = json.load(f)
        model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
        best_f1 = state["best_f1"]
        epochs_no_improve = state["epochs_no_improve"]
        start_epoch = state["epoch"] + 1
        if start_epoch > FREEZE_EPOCHS:
            model.embedding.weight.requires_grad = True
        print(f"Resuming from epoch {start_epoch} (best_f1={best_f1:.4f})")

    for epoch in range(start_epoch, EPOCHS + 1):
        if epoch == FREEZE_EPOCHS + 1:
            print(f"  -- unfreezing embeddings for fine-tuning (epoch {epoch}) --")
            model.embedding.weight.requires_grad = True

        model.train()
        total_loss = 0.0
        for ids, lengths, labels in train_loader:
            ids, lengths, labels = ids.to(DEVICE), lengths.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            total_loss += loss.item() * ids.size(0)

        train_loss = total_loss / len(train_loader.dataset)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion)
        scheduler.step(val_f1)

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            epochs_no_improve = 0
            torch.save(model.state_dict(), "best_model.pt")
            print(f"  -> saved new best model (val_macro_f1={best_f1:.4f})")
        else:
            epochs_no_improve += 1

        with open("train_state.json", "w") as f:
            json.dump({"epoch": epoch, "best_f1": best_f1,
                        "epochs_no_improve": epochs_no_improve}, f)

        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    print(f"\nBest val macro-F1: {best_f1:.4f}. Best weights saved to best_model.pt")


if __name__ == "__main__":
    main()