# predict_model.py
import joblib
import numpy as np
import pandas as pd

def load_model(model_path="xgb_model.pkl"):
    """Load trained model + metadata"""
    data = joblib.load(model_path)
    return data["model"], data["price_col"], data["category_col"], data["text_col"]

def prepare_input(current_price, competitor_prices, category, text_value=""):
    """Prepare input in the same format as training pipeline"""
    avg_competitor = np.mean(competitor_prices) if competitor_prices else current_price
    
    df = pd.DataFrame([{
        "category": category,
        "text_length": len(str(text_value)),
        "avg_competitor": avg_competitor
    }])
    
    return df

def predict_price(current_price, competitor_prices, category, text_value=""):
    model, price_col, category_col, text_col = load_model()

    df = prepare_input(current_price, competitor_prices, category, text_value)

    # Align feature names with training
    X = df[[category_col if category_col in df else "category",
            text_col if text_col in df else "text_length"]]

    prediction = model.predict(X)[0]
    return prediction

if __name__ == "__main__":
    pred = predict_price(
        current_price=250,
        competitor_prices=[230, 240, 260, 270],
        category="electronics",
        text_value="Samsung Galaxy S21"
    )
    print(f"💰 Predicted Optimal Price: {pred:.2f}")
