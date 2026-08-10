"""
STAGE 3: DATA MANAGEMENT
- Stratified train / validation / test split (70 / 15 / 15)
- Persist splits to disk so training is reproducible and auditable
- Label encoding saved alongside for consistent inference
"""
import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

RANDOM_STATE = 42
ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artifacts')
os.makedirs(ART, exist_ok=True)


def make_splits():
    df = pd.read_csv(os.path.join(ART, 'clean_data.csv'))

    le = LabelEncoder()
    df['label'] = le.fit_transform(df['Category'])

    # 70% train, 15% val, 15% test - stratified to preserve class balance in each split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df['Category'], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df['Category'], random_state=RANDOM_STATE
    )

    train_df.to_csv(os.path.join(ART, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(ART, 'val.csv'), index=False)
    test_df.to_csv(os.path.join(ART, 'test.csv'), index=False)

    with open(os.path.join(ART, 'label_classes.json'), 'w') as f:
        json.dump(list(le.classes_), f)

    print(f'[data_mgmt] train={len(train_df)}  val={len(val_df)}  test={len(test_df)}')
    print('[data_mgmt] train class distribution:')
    print(train_df['Category'].value_counts(normalize=True).round(3))
    print('[data_mgmt] label classes:', list(le.classes_))
    return train_df, val_df, test_df, le


if __name__ == '__main__':
    make_splits()