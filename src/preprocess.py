
from typing import Tuple, Dict
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from joblib import dump
from .utils import DATA_PROCESSED, save_json, save_artifact

TARGET_COL = "Churn"
DEFAULT_RAW_FILENAME = "Telco-Customer-Churn.csv"

def load_raw(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().replace(' ', '_') for c in df.columns]
    if TARGET_COL not in df.columns:
        alt = [c for c in df.columns if c.lower() == "churn"]
        if alt:
            df.rename(columns={alt[0]: TARGET_COL}, inplace=True)
    df[TARGET_COL] = df[TARGET_COL].map({"Yes":1, "No":0}).astype("Int64")
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    for drop_col in ["customerID", "customer_Id", "CustomerID"]:
        if drop_col in df.columns:
            df.drop(columns=[drop_col], inplace=True)
    df = df.dropna(subset=[TARGET_COL])
    return df

def build_transformer(df: pd.DataFrame) -> Tuple[Pipeline, list]:
    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])

    cat_cols = [c for c in X.columns if X[c].dtype == 'object' or str(X[c].dtype).startswith('category')]
    num_cols = [c for c in X.columns if c not in cat_cols]

    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True))
    ])

    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop"
    )

    pipeline = Pipeline(steps=[("pre", transformer)])

    return pipeline, (num_cols + cat_cols)

def preprocess_and_split(df: pd.DataFrame, test_size: float=0.3, random_state: int=42):
    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[TARGET_COL])
    preproc, orig_order = build_transformer(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train_t = preproc.fit_transform(X_train)
    X_test_t = preproc.transform(X_test)

    pre = preproc.named_steps["pre"]
    num_features = pre.transformers_[0][2]
    cat_features = pre.transformers_[1][2]
    cat_encoder = pre.named_transformers_["cat"].named_steps["onehot"]
    cat_out = list(cat_encoder.get_feature_names_out(cat_features))
    feat_names = list(num_features) + cat_out

    save_artifact(preproc, DATA_PROCESSED / "preprocessor.joblib")
    np.save(DATA_PROCESSED / "X_train.npy", X_train_t)
    np.save(DATA_PROCESSED / "X_test.npy", X_test_t)
    np.save(DATA_PROCESSED / "y_train.npy", y_train.values)
    np.save(DATA_PROCESSED / "y_test.npy", y_test.values)
    save_json({
        "n_train": int(X_train_t.shape[0]),
        "n_test": int(X_test_t.shape[0]),
        "n_features": int(len(feat_names)),
        "feature_names": feat_names,
        "class_balance": {
            "train_pos_rate": float(y_train.mean()),
            "test_pos_rate": float(y_test.mean())
        }
    }, DATA_PROCESSED / "meta.json")
    return X_train_t, X_test_t, y_train.values, y_test.values, feat_names

def run(csv_path: Path) -> Dict:
    df = load_raw(csv_path)
    df = clean(df)
    X_train, X_test, y_train, y_test, feat_names = preprocess_and_split(df)
    return {
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape,
        "y_train_mean": float(y_train.mean()),
        "feature_count": len(feat_names)
    }