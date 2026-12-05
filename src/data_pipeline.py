"""Dataset and deterministic stratified partitions; never fit on held-out data."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import pandas as pd
SEED = 42

def load_data():
    data = load_breast_cancer(as_frame=True)
    X = data.data.rename(columns=lambda s: s.replace(' ', '_'))
    y = (data.target == 0).astype(int).rename('malignant')
    return X, y

def split_data():
    X, y = load_data()
    dev, test = train_test_split(X.index, test_size=.20, random_state=SEED, stratify=y)
    train, val = train_test_split(dev, test_size=.25, random_state=SEED, stratify=y.loc[dev])
    assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    return [(X.loc[i].copy(), y.loc[i].copy()) for i in (train,val,test)]
