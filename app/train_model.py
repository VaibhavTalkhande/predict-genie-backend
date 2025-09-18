# app/train_model.py
import sys
import os
import re
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import scipy.sparse as sp

# Output folder for artifacts
ARTIFACT_DIR = "app/artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def load_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    logger.info(f"Columns found: {list(df.columns)}")
    return df


def detect_columns(df: pd.DataFrame):
    """
    Heuristics: prefer discounted_price for target, then any col containing 'price'.
    For category prefer columns that include 'category'.
    For text prefer product name/title/description/review_content.
    """
    price_col = None
    category_col = None
    text_col = None

    lower_cols = {c: c.lower() for c in df.columns}

    # target/price preference order
    for prefer in ["discounted_price", "final_price", "selling_price", "actual_price", "price", "amount", "cost"]:
        for orig, low in lower_cols.items():
            if prefer == low or prefer in low:
                price_col = orig
                break
        if price_col:
            break

    # category
    for orig, low in lower_cols.items():
        if "category" in low or "product_type" in low or "type" == low:
            category_col = orig
            break

    # text / name
    for orig, low in lower_cols.items():
        if any(k in low for k in ("name", "title", "description", "about", "review")):
            text_col = orig
            break

    logger.info(f"Detected columns: {price_col}, {category_col}, {text_col}")
    return price_col, category_col, text_col


def clean_price_column(series: pd.Series) -> pd.Series:
    """Clean price strings like '₹399', '1,299' into float. Non-numeric -> NaN."""
    s = series.astype(str).fillna("")
    s = s.str.replace(r"[^\d.]", "", regex=True)     # removes currency symbols, commas, etc.
    s = s.replace("", np.nan)
    return pd.to_numeric(s, errors="coerce")


def train_model(df: pd.DataFrame, price_col: str, category_col: str, text_col: str):
    # Clean target price column
    y = clean_price_column(df[price_col])
    # drop rows where target can't be parsed
    mask = ~y.isna()
    df = df.loc[mask].reset_index(drop=True)
    y = y.loc[mask].reset_index(drop=True)

    if len(df) < 10:
        logger.error("Not enough valid rows after cleaning to train. Need at least 10.")
        return

    # Category feature
    if category_col and category_col in df.columns:
        cats = df[category_col].astype(str).fillna("unknown")
    else:
        cats = pd.Series(["unknown"] * len(df))

    le = LabelEncoder()
    cat_enc = le.fit_transform(cats)

    # Text feature (TF-IDF on product name / description / review)
    if text_col and text_col in df.columns:
        texts = df[text_col].fillna("").astype(str)
    else:
        texts = pd.Series([""] * len(df))

    vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
    X_text = vectorizer.fit_transform(texts)

    # Build final feature matrix: category_enc + text vectors
    X_cat_col = np.array(cat_enc).reshape(-1, 1)
    X_final = sp.hstack([X_cat_col, X_text]).tocsr()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y, test_size=0.2, random_state=42
    )

    # Train XGBoost
    model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    logger.info("Starting model.fit() ...")
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    logger.info("Training complete.")

    # Evaluate (compute RMSE manually to support all sklearn versions)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)            # <-- compatible RMSE computation
    r2 = r2_score(y_test, preds)

    logger.info(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")

    # Save artifacts separately
    joblib.dump(model, os.path.join(ARTIFACT_DIR, "model.pkl"))
    joblib.dump(vectorizer, os.path.join(ARTIFACT_DIR, "vectorizer.pkl"))
    joblib.dump(le, os.path.join(ARTIFACT_DIR, "label_encoder.pkl"))
    meta = {"price_col": price_col, "category_col": category_col, "text_col": text_col}
    joblib.dump(meta, os.path.join(ARTIFACT_DIR, "meta.pkl"))

    logger.success(f"Model and preprocessors saved in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python app/train_model.py <dataset.csv>")
        sys.exit(1)

    dataset_path = sys.argv[1]
    df = load_dataset(dataset_path)
    price_col, category_col, text_col = detect_columns(df)

    if not price_col:
        logger.error("Could not detect a price column automatically. Please supply a dataset with a price column.")
        sys.exit(1)

    train_model(df, price_col, category_col, text_col)
