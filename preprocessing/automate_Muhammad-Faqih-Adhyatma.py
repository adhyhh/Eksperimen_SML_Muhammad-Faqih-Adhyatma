from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "view",
           "condition", "sqft_above", "sqft_basement", "house_age", "years_since_update"]
BINARY = ["waterfront", "is_renovated"]
CATEGORICAL = ["statezip"]
TARGET = "price"


def clean_data(df):
    df = df.drop_duplicates()
    valid = (df["price"] > 0) & (df["bedrooms"] > 0) & (df["bathrooms"] > 0)
    return df[valid].reset_index(drop=True)


def build_features(df):
    df = df.copy()
    sale_year = pd.to_datetime(df["date"]).dt.year
    df["house_age"] = (sale_year - df["yr_built"]).clip(lower=0)
    df["is_renovated"] = (df["yr_renovated"] > 0).astype(int)
    last_update = df[["yr_built", "yr_renovated"]].max(axis=1)
    df["years_since_update"] = (sale_year - last_update).clip(lower=0)
    # price_per_sqft dihitung dari price (kebocoran target), jadi tidak dipakai
    return df[NUMERIC + BINARY + CATEGORICAL + [TARGET]]


def split_data(df):
    train, test = train_test_split(df, test_size=0.2, random_state=42)
    # Outlier harga hanya dibuang dari data latih; data uji tetap apa adanya
    train = train[train[TARGET] <= train[TARGET].quantile(0.99)]
    return train, test


def transform(train, test):
    prep = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC),
         ("bin", "passthrough", BINARY),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        verbose_feature_names_out=False)
    prep.fit(train[NUMERIC + BINARY + CATEGORICAL])
    def apply(part):
        X = prep.transform(part[NUMERIC + BINARY + CATEGORICAL])
        out = pd.DataFrame(X, columns=prep.get_feature_names_out())
        out[TARGET] = part[TARGET].to_numpy()
        return out
    return apply(train), apply(test), prep


def save(train, test, prep, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    joblib.dump(prep, out_dir / "preprocessor.joblib")


def preprocess(raw_path, out_dir):
    df = build_features(clean_data(pd.read_csv(raw_path)))
    train, test, prep = transform(*split_data(df))
    save(train, test, prep, out_dir)
    return train, test


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    train, test = preprocess(base.parent / "house_price_raw" / "modified_data.csv",
                             base / "house_price_preprocessing")
    print("train:", train.shape, "test:", test.shape)
