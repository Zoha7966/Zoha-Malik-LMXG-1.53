"""
STAGE 4: MODEL TRAINING
- Build full sklearn Pipeline (features + classifier) so fitting only ever
  touches training data (prevents leakage from val/test into TF-IDF vocab).
- Compare Logistic Regression vs LinearSVC vs SGD (hinge) with class_weight='balanced'
  to handle the imbalance (Business is ~50% of data, Health/Energy are ~3-4%).
- Model selection via cross-validation (macro-F1, since classes are imbalanced
  and every category should matter, not just the majority one).
- Final fit on train, evaluate on held-out val, then test once at the end.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

from features import build_feature_pipeline

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artifacts')
os.makedirs(ART, exist_ok=True)


def load_splits():
    train_df = pd.read_csv(f'{ART}/train.csv')
    val_df = pd.read_csv(f'{ART}/val.csv')
    test_df = pd.read_csv(f'{ART}/test.csv')
    with open(f'{ART}/label_classes.json') as f:
        classes = json.load(f)
    return train_df, val_df, test_df, classes


def candidate_models():
    return {
        'logreg': LogisticRegression(
            max_iter=2000, class_weight='balanced', C=4.0, solver='lbfgs'
        ),
        'linear_svc': LinearSVC(
            class_weight='balanced', C=1.0, max_iter=5000
        ),
        'sgd_log': SGDClassifier(
            loss='log_loss', class_weight='balanced', alpha=1e-5,
            max_iter=2000, random_state=42
        ),
    }


def cross_validate_models(train_df):
    print('[train] 5-fold CV (macro-F1) on training data for model selection...')
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, clf in candidate_models().items():
        pipe = Pipeline([('features', build_feature_pipeline()), ('clf', clf)])
        scores = cross_val_score(
            pipe, train_df, train_df['Category'], cv=skf, scoring='f1_macro', n_jobs=1
        )
        results[name] = scores
        print(f'  {name:12s} macro-F1: mean={scores.mean():.4f}  std={scores.std():.4f}  folds={np.round(scores,3)}')
    best_name = max(results, key=lambda k: results[k].mean())
    print(f'[train] selected model: {best_name}')
    return best_name


def fit_final_pipeline(model_name, train_df):
    clf = candidate_models()[model_name]
    pipe = Pipeline([('features', build_feature_pipeline()), ('clf', clf)])
    pipe.fit(train_df, train_df['Category'])
    return pipe


def evaluate(pipe, df, split_name, classes):
    preds = pipe.predict(df)
    macro_f1 = f1_score(df['Category'], preds, average='macro')
    acc = accuracy_score(df['Category'], preds)
    print(f'\n[eval:{split_name}] accuracy = {acc:.4f}  macro-F1 = {macro_f1:.4f}')
    print(classification_report(df['Category'], preds, labels=classes, digits=3, zero_division=0))
    cm = confusion_matrix(df['Category'], preds, labels=classes)
    print(f'[eval:{split_name}] confusion matrix (rows=true, cols=pred), order={classes}')
    print(cm)
    return macro_f1, acc, preds


def main():
    train_df, val_df, test_df, classes = load_splits()

    best_name = cross_validate_models(train_df)
    pipe = fit_final_pipeline(best_name, train_df)

    val_f1, val_acc, _ = evaluate(pipe, val_df, 'validation', classes)

    # refit on train+val for the final model (common practice once model/hparams chosen),
    # then report true generalization on the untouched test set
    trainval_df = pd.concat([train_df, val_df], ignore_index=True)
    final_pipe = fit_final_pipeline(best_name, trainval_df)
    test_f1, test_acc, test_preds = evaluate(final_pipe, test_df, 'test (held-out, final)', classes)

    joblib.dump(final_pipe, f'{ART}/news_category_model.joblib')
    with open(f'{ART}/model_meta.json', 'w') as f:
        json.dump({
            'model_type': best_name,
            'classes': classes,
            'val_macro_f1': val_f1,
            'val_accuracy': val_acc,
            'test_macro_f1': test_f1,
            'test_accuracy': test_acc,
            'n_train': len(train_df), 'n_val': len(val_df), 'n_test': len(test_df),
        }, f, indent=2)

    print(f'\n[train] saved final model -> {ART}/news_category_model.joblib')
    print(f'[train] FINAL test accuracy: {test_acc:.4f}  test macro-F1: {test_f1:.4f}')


if __name__ == '__main__':
    main()