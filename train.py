import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = [
    "original_price_inr",
    "discount_amount_inr",
    "paid_price_inr",
    "promised_delivery_days",
    "actual_delivery_days",
    "historical_customer_rating",
    "previous_orders",
    "previous_returns",
]
CATEGORICAL_COLS = ["product_category", "payment_method"]
ENGINEERED_COLS = [
    "discount_percentage",
    "delivery_delay",
    "customer_return_frequency",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    for col in NUMERIC_COLS:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in CATEGORICAL_COLS:
        if col in data.columns:
            data[col] = data[col].fillna("Unknown").astype(str).str.strip()

    orig_price = data["original_price_inr"].replace(0, np.nan)
    data["discount_percentage"] = (
        (data["discount_amount_inr"] / orig_price) * 100.0
    ).fillna(0.0).clip(lower=0.0, upper=100.0)

    data["delivery_delay"] = (
        data["actual_delivery_days"] - data["promised_delivery_days"]
    ).fillna(0.0)

    prev_orders = data["previous_orders"].replace(0, np.nan)
    data["customer_return_frequency"] = (
        data["previous_returns"] / prev_orders
    ).fillna(0.0).clip(lower=0.0, upper=1.0)

    return data


def build_preprocessor() -> ColumnTransformer:
    num_features = NUMERIC_COLS + ENGINEERED_COLS
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ]
    )


def main() -> None:
    df = pd.read_csv("ecommerce_returns.csv")
    df = df.dropna(subset=["return_status"]).copy()
    df["target"] = (
        df["return_status"].astype(str).str.strip().str.lower() == "returned"
    ).astype(int)

    df = engineer_features(df)
    feature_cols = NUMERIC_COLS + ENGINEERED_COLS + CATEGORICAL_COLS
    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=150, random_state=42, class_weight="balanced"
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, random_state=42
        ),
    }

    best_name = None
    best_pipeline = None
    best_f1 = -1.0

    for name, clf in models.items():
        pipe = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("classifier", clf)]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        print(f"{name} -> Accuracy: {acc:.4f}, F1: {f1:.4f}, ROC-AUC: {auc:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipeline = pipe

    joblib.dump(best_pipeline, "model.joblib")
    print(f"Saved best model ({best_name}) with F1={best_f1:.4f} to model.joblib")

    if os.path.exists("unseen_orders.csv"):
        unseen = pd.read_csv("unseen_orders.csv")
        unseen_feat = engineer_features(unseen)[feature_cols]
        unseen["predicted_return"] = np.where(
            best_pipeline.predict(unseen_feat) == 1, "Returned", "Not Returned"
        )
        unseen["return_probability"] = best_pipeline.predict_proba(unseen_feat)[:, 1]
        unseen.to_csv("unseen_predictions.csv", index=False)
        print("Inference completed on unseen_orders.csv -> unseen_predictions.csv")


if __name__ == "__main__":
    main()