import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "num_addons"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Rule-based cleaning. Nothing here is learned from the data, so it is safe before the split."""
    df = df.copy()

    # ID column has no predictive value
    df = df.drop(columns=["customerID"], errors="ignore")

    # TotalCharges: blanks are new customers (tenure = 0) who haven't been billed yet
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[(df["tenure"] == 0) & (df["TotalCharges"].isna()), "TotalCharges"] = 0.0

    # "No internet service" / "No phone service" carry the same meaning as "No"
    # (the information is still kept in InternetService and PhoneService)
    df = df.replace({"No internet service": "No", "No phone service": "No"})

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless feature engineering (same rule applied to any row)."""
    df = df.copy()

    # 1. Tenure group (the first year is the danger zone)
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    ).astype(str)

    # 2. Number of add-on services the customer has
    df["num_addons"] = (df[ADDON_COLS] == "Yes").sum(axis=1)

    # 3. Pays automatically (bank transfer or credit card)
    df["autopay"] = df["PaymentMethod"].str.contains("automatic").map({True: "Yes", False: "No"})

    return df


def split_xy(df: pd.DataFrame):
    X = df.drop(columns=["Churn"])
    y = (df["Churn"] == "Yes").astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    passthrough = ["SeniorCitizen"]  # already 0/1

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, categorical),
        ("bin", "passthrough", passthrough),
    ])

def build_preprocessor(X: pd.DataFrame, numeric_features=None) -> ColumnTransformer:
    numeric_features = numeric_features or NUMERIC_FEATURES
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    passthrough = ["SeniorCitizen"]  # already 0/1

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical),
        ("bin", "passthrough", passthrough),
    ])