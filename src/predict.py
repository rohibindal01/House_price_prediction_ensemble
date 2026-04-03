from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_FILE


def predict_from_csv(input_csv: str, output_csv: str) -> None:
    model = joblib.load(MODEL_FILE)
    data = pd.read_csv(input_csv)
    predictions_log = model.predict(data)
    predictions = np.expm1(predictions_log)

    output = data.copy()
    output["PredictedSalePrice"] = predictions
    output.to_csv(output_csv, index=False)
    print(f"Predictions saved to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict house prices using the trained model.")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    args = parser.parse_args()
    predict_from_csv(args.input, args.output)
