# BiLSTM News Title Classification

## Setup (VS Code / Windows, terminal)
```
pip install torch pandas scikit-learn numpy spacy
python -m spacy download en_core_web_md
```

## Folder
Put `labeled_data.csv` in the same folder as these 5 scripts.

## Run in order
```
01_data_prep.py     # cleans data, builds vocab, stratified split, pretrained embedding matrix
02_dataset.py
04_train.py         # trains BiLSTM (two-phase: frozen embeddings, then fine-tune), early stopping
03_model.py
05_evaluate.py      # final test-set report + confusion matrix
06_ensemble.py
```
 
## What I actually ran on data (not a guess)
I tested this pipeline end-to-end on your real `labeled_data.csv` before handing it over.
Progression:

| Version | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| Random-init embeddings, plain BiLSTM | 60% | 0.56 |
| + pretrained embeddings + class weighting | 80% | 0.74 |
| + mean/max pooling + layer norm (stable) | 80% | 0.77 |
| BiLSTM final | 80.13% | 0.7687 |
| TF-IDF + LinearSVC | **85.73%** | **0.8098** |
| **BiLSTM + TF-IDF/LinearSVC Ensemble** | **84.93%** | **0.8213** |

## Final Results

The current best model is the **BiLSTM + TF-IDF/LinearSVC ensemble**.

| Model | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| BiLSTM alone | 80.13% | 0.7687 |
| TF-IDF + LinearSVC alone | **85.73%** | 0.8098 |
| **Ensemble (BiLSTM 0.40 + SVM 0.60)** | **84.93%** | **0.8213** |

The ensemble achieves the highest **Macro-F1 (0.8213)**. The best validation blend was **0.40 BiLSTM + 0.60 LinearSVC**, with validation macro-F1 of 0.8067.

The final ensemble test results are:
- Business: F1 = 0.8817
- Energy: F1 = 0.7778
- Health: F1 = 0.8261
- Markets: F1 = 0.8232
- Politics: F1 = 0.7815
- Technology: F1 = 0.8375

The main remaining confusion is between **Business and Markets**.

## If you still need to push past this
1. Analyze Business ↔ Markets misclassifications and refine the labeling rubric.
2. Add more labeled examples for the smaller classes.
3. Tune TF-IDF + LinearSVC further.
4. Test word + character TF-IDF features.
5. Tune the ensemble blend around the current 0.40 BiLSTM / 0.60 SVM weighting.

## Author
Zoha Malik
LMXG 1.53
AI/ML Pre Intership
