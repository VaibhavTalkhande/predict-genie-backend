import pandas as pd

def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize Kaggle datasets into schema required for training:
    [current_price, competitor_prices, category, optimal_price]
    """

    df = df.copy()

    # -------------------
    # 1. Map price columns
    # -------------------
    # Try common names
    price_candidates = ["price", "current_price", "selling_price", "list_price"]
    target_candidates = ["optimal_price", "target_price", "selling_price", "best_price"]

    # Current price
    current_col = next((c for c in df.columns if c.lower() in price_candidates), None)
    if current_col is None:
        raise ValueError("No valid current price column found in dataset")
    df["current_price"] = df[current_col]

    # Target price (label)
    target_col = next((c for c in df.columns if c.lower() in target_candidates), None)
    if target_col is None:
        raise ValueError("No valid target/optimal price column found in dataset")
    df["optimal_price"] = df[target_col]

    # -------------------
    # 2. Competitor prices
    # -------------------
    # Some datasets may have competitor1, competitor2, competitor3...
    competitor_cols = [c for c in df.columns if "competitor" in c.lower()]
    if competitor_cols:
        df["competitor_prices"] = df[competitor_cols].values.tolist()
    else:
        # If no competitor columns exist, approximate using price variations
        df["competitor_prices"] = df["current_price"].apply(lambda x: [x * 0.9, x * 1.05])

    # -------------------
    # 3. Category column
    # -------------------
    category_candidates = ["category", "product_type", "type", "class"]
    cat_col = next((c for c in df.columns if c.lower() in category_candidates), None)
    if cat_col is None:
        df["category"] = "general"
    else:
        df["category"] = df[cat_col].astype(str)

    # -------------------
    # 4. Keep only required
    # -------------------
    return df[["current_price", "competitor_prices", "category", "optimal_price"]]
