
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "raw" / "train.csv"
OUTPUT = ROOT / "data" / "train_clean.csv"


def clean_data(df):
    df = df.drop_duplicates().copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    valid_stops = df.loc[df["stops"] > 0, "stops"]

    if valid_stops.empty:
        raise ValueError("No valid positive stops available")

    median_stops = valid_stops.median()

    invalid_stops = df["stops"].isna() | (df["stops"] <= 0)

    df.loc[invalid_stops, "stops"] = median_stops

    df = df.drop(columns=["delay_logged_by_conductor"])

    return df
if __name__ == "__main__":
    df = pd.read_csv(INPUT)

    print("Original rows:", len(df))

    cleaned = clean_data(df)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT, index=False)

    print("Cleaned rows:", len(cleaned))
    print("Invalid stops:", (cleaned["stops"] <= 0).sum())
    print("Output saved:", OUTPUT)