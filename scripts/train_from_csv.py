#!/usr/bin/env python3
import csv
import json
import math
import argparse
import requests

def parse_args():
    ap = argparse.ArgumentParser(description="Train FastAPI model from a CSV")
    ap.add_argument("--api", default="http://localhost:8000/train", help="Train endpoint URL")
    ap.add_argument("--csv", required=True, help="Path to input CSV")
    ap.add_argument("--timeout", type=int, default=120, help="HTTP timeout seconds")
    ap.add_argument("--limit", type=int, default=0, help="Optional max rows to send (0 = all)")
    return ap.parse_args()

def to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None

# EDIT THIS mapping to your dataset columns
# Example assumed columns: product_name, category, price_current, price_optimal, comp1, comp2, comp3
def row_to_payload(row: dict) -> dict:
    current = to_float(row.get("price_current"))
    optimal = to_float(row.get("price_optimal"))

    # Build competitor list from optional columns; include only finite numbers
    comps = []
    for key in ("comp1", "comp2", "comp3"):
        val = to_float(row.get(key))
        if val is not None:
            comps.append(val)

    # Ensure non-empty competitor list; if none, mirror current to satisfy schema
    if not comps and current is not None:
        comps = [current]

    category = (row.get("category") or "general").strip() or "general"

    return {
        "current_price": current,
        "competitor_prices": comps,
        "category": category,
        "optimal_price": optimal,
    }

def main():
    args = parse_args()
    rows = []
    with open(args.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            item = row_to_payload(r)
            # Basic guards: required fields must be present
            if (
                item["current_price"] is not None
                and item["optimal_price"] is not None
                and isinstance(item["competitor_prices"], list)
                and len(item["competitor_prices"]) > 0
            ):
                rows.append(item)
            if args.limit and len(rows) >= args.limit:
                break

    if len(rows) < 10:
        print(f"Need at least 10 valid rows; got {len(rows)}")
        return

    payload = {"data": rows}
    print(f"Sending {len(rows)} rows to {args.api} ...")
    resp = requests.post(args.api, json=payload, timeout=args.timeout)
    print(resp.status_code, resp.text)

if __name__ == "__main__":
    main()
