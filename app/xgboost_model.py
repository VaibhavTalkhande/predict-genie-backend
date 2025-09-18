import os, re, joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from typing import Dict, List, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from loguru import logger


class XGBoostPriceModel:
    def __init__(self):
        self.model: Optional[xgb.XGBRegressor] = None
        self.scaler: Optional[StandardScaler] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_names: List[str] = []
        self.is_trained: bool = False
        self.mode: Optional[str] = None  # "competitor" or "kaggle"

    # -------------------------
    # Competitor style features
    # -------------------------
    def _create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "competitor_prices" in df.columns:
            df["min_comp"] = df["competitor_prices"].apply(min)
            df["max_comp"] = df["competitor_prices"].apply(max)
            df["avg_comp"] = df["competitor_prices"].apply(np.mean)
            df["std_comp"] = df["competitor_prices"].apply(np.std)

            eps = 1e-9
            df["ratio_min"] = df["current_price"] / np.maximum(df["min_comp"], eps)
            df["ratio_max"] = df["current_price"] / np.maximum(df["max_comp"], eps)
            df["ratio_avg"] = df["current_price"] / np.maximum(df["avg_comp"], eps)

        if "category" in df.columns:
            cats = df["category"].fillna("unknown").astype(str)
            df["cat_enc"] = self._encode_categories(cats)
        else:
            df["cat_enc"] = 0

        return df.drop(columns=["competitor_prices", "category"], errors="ignore").select_dtypes(include=[np.number])

    # -------------------------
    # Kaggle preprocessing
    # -------------------------
    @staticmethod
    def _clean_price(price_str):
        try:
            return float(re.sub(r"[^\d.]", "", str(price_str))) if pd.notna(price_str) else 0.0
        except:
            return 0.0

    @staticmethod
    def _clean_discount(discount_str):
        try:
            return float(re.sub(r"[^\d.]", "", str(discount_str))) if pd.notna(discount_str) else 0.0
        except:
            return 0.0

    def _detect_column(self, df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        """Find a matching column in df for any candidate keyword."""
        lower_cols = {c.lower(): c for c in df.columns}
        for cand in candidates:
            for col_low, col_orig in lower_cols.items():
                if cand in col_low:
                    return col_orig
        return None

    # -------------------------
    # Robust Category Encoding
    # -------------------------
    def _encode_categories(self, cats: pd.Series) -> pd.Series:
        cats = cats.fillna("unknown").astype(str)

        if self.label_encoder is None:
            # First time fit with all categories + "unknown"
            all_classes = list(cats.unique())
            if "unknown" not in all_classes:
                all_classes.append("unknown")
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(all_classes)
        else:
            # Refit with union of old + new + "unknown"
            existing = set(self.label_encoder.classes_)
            new_classes = set(cats.unique())
            combined = sorted(existing.union(new_classes).union({"unknown"}))

            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(combined)

        # Map unseen to "unknown"
        known_classes = set(self.label_encoder.classes_)
        cats = cats.apply(lambda c: c if c in known_classes else "unknown")
        return self.label_encoder.transform(cats)

    def preprocess(self, df: pd.DataFrame):
        # Detect columns flexibly
        actual_col = self._detect_column(df, ["actual_price", "retail_price", "list_price", "price"])
        discounted_col = self._detect_column(df, ["discounted_price", "final_price", "selling_price"])
        discount_col = self._detect_column(df, ["discount_percentage", "discount"])
        rating_col = self._detect_column(df, ["rating", "stars"])
        rating_count_col = self._detect_column(df, ["rating_count", "reviews", "review_count"])
        category_col = self._detect_column(df, ["category", "product_type", "type", "group"])

        # --- Price handling ---
        if not actual_col and not discounted_col:
            raise KeyError(f"No usable price column found. Available: {df.columns.tolist()}")

        if actual_col:
            df["actual_price"] = df[actual_col].apply(self._clean_price)
        else:
            df["actual_price"] = df[discounted_col].apply(self._clean_price)

        if discounted_col:
            df["discounted_price"] = df[discounted_col].apply(self._clean_price)
        else:
            df["discounted_price"] = df["actual_price"]

        # --- Discount handling ---
        if discount_col:
            df["discount_percentage"] = df[discount_col].apply(self._clean_discount)
        else:
            df["discount_percentage"] = 0.0

        # --- Ratings ---
        df["rating"] = pd.to_numeric(df[rating_col], errors="coerce").fillna(0) if rating_col else 0.0
        df["rating_count"] = pd.to_numeric(df[rating_count_col], errors="coerce").fillna(0) if rating_count_col else 0.0

        # --- Category ---
        if category_col:
            df["category_enc"] = self._encode_categories(df[category_col])
        else:
            df["category_enc"] = 0

        features = df[["actual_price", "discount_percentage", "rating", "rating_count", "category_enc"]]
        target = df["discounted_price"]

        return features, target

    # -------------------------
    # Train
    # -------------------------
    def train(self, df: pd.DataFrame, target_col: str = "optimal_price", mode: str = "competitor"):
        if len(df) < 10:
            return {"error": "Not enough training data. Provide at least 10 rows."}

        self.mode = mode

        if mode == "competitor":
            X = self._create_features(df.copy())
            y = df[target_col]
            self.feature_names = X.columns.tolist()

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)

        elif mode == "kaggle":
            X, y = self.preprocess(df)
            self.feature_names = X.columns.tolist()
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            self.scaler = None
            X_train_scaled, X_test_scaled = X_train, X_test

        else:
            raise ValueError("Unsupported training mode")

        self.model = xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            objective="reg:squarederror", random_state=42, tree_method="hist"
        )
        self.model.fit(X_train_scaled, y_train)

        preds = self.model.predict(X_test_scaled)
        metrics = {
            "mae": float(mean_absolute_error(y_test, preds)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "r2": float(r2_score(y_test, preds))
        }
        self.is_trained = True
        return metrics

    # -------------------------
    # Predict
    # -------------------------
    def predict(self, df: pd.DataFrame) -> Dict[str, any]:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() or load_model() first.")

        if self.mode == "competitor":
            X = self._create_features(df.copy())
            for feat in self.feature_names:
                if feat not in X.columns:
                    X[feat] = 0
            X = X[self.feature_names]
            X_scaled = self.scaler.transform(X)
            preds = self.model.predict(X_scaled)

            results = []
            for i, pred in enumerate(preds):
                if "competitor_prices" in df.columns:
                    comp = df["competitor_prices"].iloc[i]
                    if comp:
                        min_c, max_c, avg_c = min(comp), max(comp), np.mean(comp)
                        blended = 0.7 * pred + 0.3 * avg_c
                        clamped = max(min_c, min(blended, max_c))
                        results.append(float(clamped))
                        continue
                results.append(float(pred))
            return {"predicted_price": results[0] if len(results) == 1 else results}

        elif self.mode == "kaggle":
            X, _ = self.preprocess(df)
            preds = self.model.predict(X)
            return {"predicted_price": float(preds[0]) if len(preds) == 1 else preds.tolist()}

        else:
            raise ValueError(f"Unknown model mode: {self.mode}")

    # -------------------------
    # Save & Load
    # -------------------------
    def save(self, path="app/artifacts"):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.model, os.path.join(path, "model.pkl"))
        joblib.dump(self.scaler, os.path.join(path, "scaler.pkl"))
        joblib.dump(self.label_encoder, os.path.join(path, "label_encoder.pkl"))
        joblib.dump(self.feature_names, os.path.join(path, "feature_names.pkl"))
        joblib.dump(self.mode, os.path.join(path, "mode.pkl"))
        logger.info(f"✅ Model saved at {path} with mode={self.mode}")

    def load(self, path="app/artifacts"):
        self.model = joblib.load(os.path.join(path, "model.pkl"))
        self.scaler = joblib.load(os.path.join(path, "scaler.pkl"))
        self.label_encoder = joblib.load(os.path.join(path, "label_encoder.pkl"))
        self.feature_names = joblib.load(os.path.join(path, "feature_names.pkl"))
        self.mode = joblib.load(os.path.join(path, "mode.pkl"))
        self.is_trained = True
        logger.info(f"✅ Model loaded from {path} with mode={self.mode}")
