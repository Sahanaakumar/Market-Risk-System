# model_training.py
# Trains a RandomForestClassifier (risk level) and a RandomForestRegressor
# (future price), evaluates both, and saves them with pickle.

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error,
)

from feature_engineering import FEATURE_COLS

MODEL_DIR      = "models"
CLF_PATH       = os.path.join(MODEL_DIR, "risk_model.pkl")
REG_PATH       = os.path.join(MODEL_DIR, "price_model.pkl")
ENCODER_PATH   = os.path.join(MODEL_DIR, "label_encoder.pkl")


# ── Classifier ────────────────────────────────────────────────────────────────

def train_classifier(df: pd.DataFrame):
    """
    Train RandomForestClassifier to predict Risk_Level.
    Returns: clf, le, metrics_dict, feature_importance_df, X_test, y_test, y_pred
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    X = df[FEATURE_COLS]
    le = LabelEncoder()
    y = le.fit_transform(df["Risk_Level"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    metrics = {
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "F1-Score":  round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    }

    fi = pd.DataFrame({
        "Feature":    FEATURE_COLS,
        "Importance": clf.feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    cm = confusion_matrix(y_test, y_pred)

    # Persist
    with open(CLF_PATH,     "wb") as f: pickle.dump(clf, f)
    with open(ENCODER_PATH, "wb") as f: pickle.dump(le,  f)

    return clf, le, metrics, fi, cm, X_test, y_test, y_pred, le.classes_


# ── Regressor ─────────────────────────────────────────────────────────────────

def train_regressor(df: pd.DataFrame):
    """
    Train RandomForestRegressor to predict Close price.
    Returns: reg, reg_metrics_dict
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    X = df[FEATURE_COLS]
    y = df["Close"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    reg = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    reg_metrics = {
        "MAE":  round(mean_absolute_error(y_test, y_pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
    }

    with open(REG_PATH, "wb") as f: pickle.dump(reg, f)

    return reg, reg_metrics


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_models():
    """Load persisted classifier, regressor, and label encoder."""
    with open(CLF_PATH,     "rb") as f: clf = pickle.load(f)
    with open(REG_PATH,     "rb") as f: reg = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f: le  = pickle.load(f)
    return clf, reg, le
